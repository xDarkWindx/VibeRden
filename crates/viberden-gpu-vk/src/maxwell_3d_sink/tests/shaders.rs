//! Shader fetch, translation failures and dumps.

use std::sync::atomic::Ordering;

use viberden_gpu_core::maxwell::{
    GpuExecError, GpuMemoryBus, GpuMemoryReader, Maxwell3dDrawSink, Maxwell3dRenderTarget,
    Maxwell3dShaderProgramSnapshot, Maxwell3dSurfaceLayout,
};
use viberden_gpu_core::{GpuVAddrRange, Maxwell3dConstBufferBinding};
use viberden_policy::GpuResidencyMode;
use viberden_shader::frontend::ampere::pack_instructions;
use viberden_shader::frontend::maxwell::pack_bundles;
use viberden_shader::{MaxwellHeader, ShaderStage};
use viberden_types::{ByteLen, GpuVAddr};

use super::super::dirty_ssbo::DirtySsboIndex;
use super::super::shader_code::{
    MAX_SHADER_CODE_BYTES, ShaderBytecodeCache, fetch_ampere_sass_instructions,
    fetch_maxwell_shader_bytecode,
};
use super::super::{VkMaxwell3dSink, VkMaxwell3dSinkConfig};
use super::{
    PRED_PT, ResidentTestBus, SparseBus, build_shader_stream, enc_bra, enc_exit, enc_mov32i,
    enc_nop, sample_draw_snapshot,
};

/// Memory whose bytes from `owed` on are still in the GPU.
struct OwingBus {
    inner: SparseBus,
    owed: u64,
    reads: u32,
    waits: u32,
}

impl GpuMemoryReader for OwingBus {
    fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
        self.reads += 1;
        self.waits += u32::from(gpu_va.get() + dst.len() as u64 > self.owed);
        self.inner.read_gpu(gpu_va, dst)
    }
}

impl GpuMemoryBus for OwingBus {
    fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
        self.inner.write_gpu(gpu_va, src)
    }

    fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
        self.inner.increment_syncpoint(id)
    }

    fn gpu_ticks(&self) -> u64 {
        0
    }

    fn resolve_single_span_phys(&self, gpu_va: GpuVAddr, _len: ByteLen) -> Option<u64> {
        Some(gpu_va.get())
    }

    fn owes_physical_range(&self, phys: u64, len: u64) -> bool {
        phys + len > self.owed
    }
}

#[test]
fn a_program_is_read_without_waiting_for_what_the_gpu_wrote_behind_it() {
    const MOV: [u32; 4] = [0x0004_7802, 0, 0x0F00, 0x000F_CC00];
    const EXIT: [u32; 4] = [0x0000_794D, 0, 0x0380_0000, 0x000F_EA00];
    let mut code = vec![enc_nop(); 60];
    code.push(enc_exit());
    let header = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
    let maxwell = build_shader_stream(header, &code);
    let ampere = pack_instructions(&[MOV, MOV, MOV, EXIT]);
    for (program, is_ampere) in [(maxwell, false), (ampere, true)] {
        let end = 0x4000 + program.len() as u64;
        for (owed, waits) in [(0x5000, 0), (end, 0), (end - 8, 1)] {
            let mut bus = OwingBus {
                inner: SparseBus::default(),
                owed,
                reads: 0,
                waits: 0,
            };
            bus.inner.map_zero(0x4000, 0x1000);
            bus.inner.write_bytes(0x4000, &program);
            let at = GpuVAddr::new(0x4000);
            let read = if is_ampere {
                fetch_ampere_sass_instructions(at, &mut bus)
            } else {
                fetch_maxwell_shader_bytecode(at, ShaderStage::Vertex, &mut bus)
            };
            assert_eq!(read.unwrap(), program);
            assert_eq!(bus.waits, waits, "owed from {owed:#x}, {is_ampere}");
            // The header of Maxwell and the rest of the page, when nothing is in the way.
            let reads = 1 + u32::from(!is_ampere);
            assert!(owed != 0x5000 || bus.reads == reads, "{}", bus.reads);
        }
    }
}

#[test]
fn shader_fetcher_handles_bra_unmapped_tail_and_fail_closed_cases() {
    let mut bus = SparseBus::default();
    // Zero VA and unmapped VA fail closed.
    assert!(fetch_maxwell_shader_bytecode(GpuVAddr::ZERO, ShaderStage::Vertex, &mut bus).is_err());
    assert!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x1000), ShaderStage::Vertex, &mut bus)
            .is_err()
    );

    // Stage mismatch fails closed.
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let fs_stream = build_shader_stream(fs_hdr, &[enc_exit()]);
    bus.write_bytes(0x2000, &fs_stream);
    assert!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x2000), ShaderStage::Vertex, &mut bus)
            .is_err()
    );
    assert_eq!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x2000), ShaderStage::Fragment, &mut bus)
            .unwrap(),
        fs_stream
    );

    // Forward BRA jumping past an earlier EXIT continues fetching through the target EXIT.
    // Bundle 0: slot0(off=8)=BRA +24 -> target 40 (bundle 1 slot0), slot1(off=16)=EXIT, slot2(off=24)=NOP
    // Bundle 1: slot0(off=40)=NOP, slot1(off=48)=EXIT
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
    let bra_stream = build_shader_stream(
        vs_hdr,
        &[
            enc_bra(0, false, 24),
            enc_exit(),
            enc_nop(),
            enc_nop(),
            enc_exit(),
        ],
    );
    bus.write_bytes(0x4000, &bra_stream);
    assert_eq!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x4000), ShaderStage::Vertex, &mut bus)
            .unwrap(),
        bra_stream
    );

    // Forward BRA targeting unmapped memory after an earlier EXIT stops cleanly on unmapped bundle.
    let unmapped_tail_stream =
        build_shader_stream(vs_hdr, &[enc_bra(0, false, 64), enc_exit(), enc_nop()]);
    bus.write_bytes(0x6000, &unmapped_tail_stream);
    assert_eq!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x6000), ShaderStage::Vertex, &mut bus)
            .unwrap(),
        unmapped_tail_stream
    );

    // Missing EXIT within ceiling fails closed.
    let mut no_exit = Vec::from(vs_hdr);
    let bundle_count = usize::try_from(MAX_SHADER_CODE_BYTES / 32).unwrap();
    let nop_bundle = pack_bundles(&[enc_nop(), enc_nop(), enc_nop()]);
    for _ in 0..bundle_count {
        no_exit.extend_from_slice(&nop_bundle);
    }
    bus.write_bytes(0x10_0000, &no_exit);
    assert!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x10_0000), ShaderStage::Vertex, &mut bus)
            .is_err()
    );
}

#[test]
fn shader_fetch_tracks_pbk_ssy_pcnt_forward_targets_and_sched_alignment() {
    let mut bus = SparseBus::default();
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
    let enc_conv = |op12: u64, rel_bytes: i32| -> u64 {
        let off24 = u64::from(rel_bytes.cast_unsigned() & 0x00FF_FFFF);
        (op12 << 48) | (off24 << 20) | PRED_PT | 0x0F
    };

    // 1) PBK, SSY, and PCNT forward targets each extend fetch past an early unconditional EXIT.
    // Slot 0 (0x08): PBK/SSY/PCNT +24 -> 0x28 (bundle 1); Slot 1 (0x10): EXIT;
    // Slot 3 (0x28): EXIT. Must fetch 2 bundles (80 + 64 bytes).
    for (idx, op12) in [0xE2A0u64, 0xE290u64, 0xE2B0u64].into_iter().enumerate() {
        let va = 0x4000u64.wrapping_add(u64::try_from(idx).unwrap() * 0x1000);
        let stream = build_shader_stream(
            vs_hdr,
            &[enc_conv(op12, 24), enc_exit(), enc_nop(), enc_exit()],
        );
        bus.write_bytes(va, &stream);
        let fetched =
            fetch_maxwell_shader_bytecode(GpuVAddr::new(va), ShaderStage::Vertex, &mut bus)
                .unwrap();
        assert_eq!(fetched.len(), 80 + 64, "op12=0x{op12:04x}");
    }

    // 2) Forward target landing on a bundle scheduling boundary (% 32 == 0) aligns to +8,
    // forcing fetch of bundle 1 even when early EXIT sits at end of bundle 0 (0x18).
    // Slot 0 (0x08): PBK +16 -> 0x20 (aligned to 0x28); Slot 2 (0x18): EXIT; Slot 3 (0x28): EXIT.
    let sched_stream = build_shader_stream(
        vs_hdr,
        &[enc_conv(0xE2A0, 16), enc_nop(), enc_exit(), enc_exit()],
    );
    bus.write_bytes(0x7000, &sched_stream);
    assert_eq!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x7000), ShaderStage::Vertex, &mut bus)
            .unwrap()
            .len(),
        80 + 64
    );

    // 3) is_cbuf = 1 (bit 5) on PBK / BRA is ignored and does NOT extend fetch past early EXIT.
    for cbuf_insn in [
        enc_conv(0xE2A0, 24) | (1u64 << 5),
        enc_bra(7, false, 24) | (1u64 << 5),
    ] {
        let va = 0x8000;
        let stream = build_shader_stream(vs_hdr, &[cbuf_insn, enc_exit(), enc_nop(), enc_exit()]);
        bus.write_bytes(va, &stream);
        assert_eq!(
            fetch_maxwell_shader_bytecode(GpuVAddr::new(va), ShaderStage::Vertex, &mut bus)
                .unwrap()
                .len(),
            80 + 32
        );
    }
}

#[test]
fn fetch_maxwell_shader_bytecode_tracks_forward_pret_target() {
    let hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    // Bundle 0: 0x08 PRET -> 0x28 (rel = +24, unpredicated bits [19:16]==0), 0x10 EXIT, 0x18 NOP
    // Bundle 1: 0x28 EXIT (return target)
    let pret_fwd = (0xE270u64 << 48) | (24u64 << 20);
    let nop = (0x50B0u64 << 48) | (7u64 << 16);
    let code = pack_bundles(&[pret_fwd, enc_exit(), nop, enc_exit()]);
    let mut bus = SparseBus::default();
    let va = 0x5000_0000u64;
    bus.write_bytes(va, &hdr);
    bus.write_bytes(va + 80, &code);
    let fetched =
        fetch_maxwell_shader_bytecode(GpuVAddr::new(va), ShaderStage::Fragment, &mut bus).unwrap();
    // Header (80) + 2 bundles (64) = 144 bytes; without PRET tracking it would stop at bundle 0 (112).
    assert_eq!(fetched.len(), 80 + 64);
}

#[test]
fn shader_watchdog_reports_and_pipelines_evicted_are_surfaced() {
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    assert_eq!(sink.shader_watchdog_reports(), 0);
    assert_eq!(sink.last_shader_watchdog(), None);
    assert_eq!(sink.pipelines_evicted(), 0);

    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 1.0f32.to_bits()),
            enc_mov32i(1, 0.0f32.to_bits()),
            enc_mov32i(2, 0.0f32.to_bits()),
            enc_mov32i(3, 1.0f32.to_bits()),
            enc_exit(),
        ],
    );
    let cfg = viberden_shader::TranslateConfig {
        watchdog_threshold_ms: 0,
        ..viberden_shader::TranslateConfig::default()
    };
    let _ = sink
        .translate_stage_shader(&fs, &cfg, "maxwell3d_fs_translate_failed")
        .unwrap();
    assert!(sink.shader_watchdog_reports() >= 1);
    let last = sink.last_shader_watchdog().unwrap();
    assert!(
        last.contains("pass=")
            && last.contains("elapsed_ms=")
            && last.contains("ir_nodes=")
            && last.contains("hash="),
        "unexpected watchdog format: {last}"
    );

    sink.image.pipelines_evicted.store(3, Ordering::Relaxed);
    assert_eq!(sink.pipelines_evicted(), 3);
}

#[test]
fn failed_shader_dump_writes_bin_and_err_txt_on_translate_failure() {
    let dir = std::env::temp_dir().join(format!(
        "viberden-failed-shader-dump-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    sink.set_failed_shader_dump_dir(Some(dir.clone()));

    let bad_bytes = [0xDE_u8, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04];
    let mut expected_hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in &bad_bytes {
        expected_hash ^= u64::from(b);
        expected_hash = expected_hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let expected_bin = dir.join(format!("vs_{expected_hash:016x}.bin"));
    let expected_err = dir.join(format!("vs_{expected_hash:016x}.err.txt"));

    let cfg = viberden_shader::TranslateConfig::default();
    let err = sink
        .translate_stage_shader(&bad_bytes, &cfg, "maxwell3d_vs_translate_failed")
        .unwrap_err();
    assert_eq!(
        err,
        GpuExecError::InvalidSurface("maxwell3d_vs_translate_failed")
    );
    assert_eq!(std::fs::read(&expected_bin).unwrap(), bad_bytes);
    let txt = std::fs::read_to_string(&expected_err).unwrap();
    assert!(txt.contains("stage=vs\n"));
    assert!(txt.contains("tag=maxwell3d_vs_translate_failed\n"));
    assert!(txt.contains("error="));

    let fs_err = sink
        .translate_stage_shader(&bad_bytes, &cfg, "maxwell3d_fs_translate_failed")
        .unwrap_err();
    assert_eq!(
        fs_err,
        GpuExecError::InvalidSurface("maxwell3d_fs_translate_failed")
    );
    assert!(dir.join(format!("fs_{expected_hash:016x}.bin")).is_file());
    assert_eq!(sink.failed_shader_dump_errors(), 0);
    assert_eq!(sink.last_failed_shader_dump_error(), None);
    let _ = std::fs::remove_dir_all(&dir);

    // 1) Dump path is an existing regular file -> `create_dir_all` fails and reports error.
    let file_blocker = std::env::temp_dir().join(format!(
        "viberden-failed-shader-blocker-{}.txt",
        std::process::id()
    ));
    std::fs::write(&file_blocker, b"not-a-dir").unwrap();
    sink.set_failed_shader_dump_dir(Some(file_blocker.clone()));
    let _ = sink
        .translate_stage_shader(&bad_bytes, &cfg, "maxwell3d_vs_translate_failed")
        .unwrap_err();
    assert_eq!(sink.failed_shader_dump_errors(), 1);
    assert!(
        sink.last_failed_shader_dump_error()
            .is_some_and(|e| e.contains("failed-shader dump dir"))
    );
    assert!(
        sink.last_vk_error()
            .is_some_and(|e| e.contains("failed shader dump I/O error:"))
    );
    let _ = std::fs::remove_file(&file_blocker);

    // 2) `<stem>.bin` is an existing directory -> `.bin` write fails and reports error.
    let bin_dir = std::env::temp_dir().join(format!(
        "viberden-failed-shader-binerr-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&bin_dir);
    std::fs::create_dir_all(bin_dir.join(format!("vs_{expected_hash:016x}.bin"))).unwrap();
    sink.set_failed_shader_dump_dir(Some(bin_dir.clone()));
    let _ = sink
        .translate_stage_shader(&bad_bytes, &cfg, "maxwell3d_vs_translate_failed")
        .unwrap_err();
    assert_eq!(sink.failed_shader_dump_errors(), 2);
    assert!(
        sink.last_failed_shader_dump_error()
            .is_some_and(|e| e.contains("failed shader binary"))
    );
    let _ = std::fs::remove_dir_all(&bin_dir);

    // 3) `<stem>.err.txt` is an existing directory -> `.err.txt` write fails and reports error.
    let err_dir = std::env::temp_dir().join(format!(
        "viberden-failed-shader-txterr-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&err_dir);
    std::fs::create_dir_all(err_dir.join(format!("vs_{expected_hash:016x}.err.txt"))).unwrap();
    sink.set_failed_shader_dump_dir(Some(err_dir.clone()));
    let _ = sink
        .translate_stage_shader(&bad_bytes, &cfg, "maxwell3d_vs_translate_failed")
        .unwrap_err();
    assert_eq!(sink.failed_shader_dump_errors(), 3);
    assert!(
        sink.last_failed_shader_dump_error()
            .is_some_and(|e| e.contains("failed shader error report"))
    );
    let _ = std::fs::remove_dir_all(&err_dir);
}

/// Vertex shader that branches through the first of the four words at `c[2][0x10]`. It writes
/// `value` to the address at `c[0][0]` if the word is 0, and the next number if it is 32.
fn shader_with_jump_table(value: u32) -> Vec<u8> {
    let store_r4 = (0xEEDCu64 << 48) | (1u64 << 45) | PRED_PT | 4; // STG.E.U32 [R0], R4
    build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[], 0xF, &[]),
        &[
            (0xEF95u64 << 48) | PRED_PT | (255u64 << 8), // LDC.64 R0, c[0][0]
            // IMNMX R8, R9, 3, PT
            (0x3820u64 << 48) | (7u64 << 39) | (3u64 << 20) | PRED_PT | (9u64 << 8) | 8,
            (0x3848u64 << 48) | (2u64 << 20) | PRED_PT | (8u64 << 8) | 8, // SHL R8, R8, 2
            // LDC R8, c[2][R8 + 0x10]
            (0xEF94u64 << 48) | (2u64 << 36) | (0x10u64 << 20) | PRED_PT | (8u64 << 8) | 8,
            (0xE250u64 << 48) | PRED_PT | (8u64 << 8) | 0xF, // BRX R8
            enc_mov32i(4, value),
            store_r4,
            enc_exit(),
            enc_mov32i(4, value + 1),
            store_r4,
            enc_exit(),
        ],
    )
}

/// Games put the constants of each draw somewhere else. A shader with a jump table in them is the
/// same one as long as the table is.
#[test]
fn a_shader_is_the_same_while_the_words_of_its_jump_table_are() {
    const CODE: u64 = 0x3_0000;
    let mut bus = ResidentTestBus::new(0x10_0000);
    let code = shader_with_jump_table(1);
    bus.inner.write_bytes(CODE, &code);
    let table = [0u32, 8, 16, 24];
    let places = [0x4_0000u64, 0x5_0100, 0x6_0200];
    for at in places {
        bus.inner.map_zero(at, 0x20);
        bus.inner.write_words(at + 0x10, &table);
    }
    let mut cache = ShaderBytecodeCache::default();
    let dirty = DirtySsboIndex::default();
    let mut fetch = |bus: &mut ResidentTestBus, at: u64, size: u32| {
        let mut cbufs = [None; 18];
        cbufs[2] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(at),
            size,
        });
        cache.fetch_graphics_with_jump_tables(
            GpuVAddr::new(CODE),
            ShaderStage::Vertex,
            false,
            &cbufs,
            None,
            &dirty,
            bus,
        )
    };
    let words = |shader: &[u8]| -> Vec<u32> {
        let tail = &shader[code.len()..][..16];
        let words = tail.as_chunks::<4>().0.iter();
        words.map(|word| u32::from_le_bytes(*word)).collect()
    };

    let (first, digest) = fetch(&mut bus, places[0], 0x20).unwrap();
    assert_eq!(words(&first), table);
    assert!(digest.is_some());
    for at in places {
        let (again, same) = fetch(&mut bus, at, 0x20).unwrap();
        assert!(std::sync::Arc::ptr_eq(&first, &again));
        assert_eq!(same, digest);
    }
    assert!(matches!(
        fetch(&mut bus, places[1], 0x1F),
        Err(GpuExecError::InvalidSurface("maxwell3d_jump_table_oob"))
    ));

    bus.cpu_write(places[2] + 0x1C, &40u32.to_le_bytes());
    let (other, other_digest) = fetch(&mut bus, places[2], 0x20).unwrap();
    assert_eq!(words(&other), [0, 8, 16, 40]);
    assert_ne!(other_digest, digest);
    // Both tables are known now, wherever they are.
    bus.cpu_write(places[0] + 0x1C, &40u32.to_le_bytes());
    for (at, want) in places.into_iter().zip([&other, &first, &other]) {
        let (found, _) = fetch(&mut bus, at, 0x20).unwrap();
        assert!(std::sync::Arc::ptr_eq(want, &found));
    }
    // The one in use stays, however many tables others have.
    for word in 0..12u32 {
        bus.cpu_write(places[1] + 0x1C, &(48 + word * 8).to_le_bytes());
        fetch(&mut bus, places[1], 0x20).unwrap();
        let (found, _) = fetch(&mut bus, places[0], 0x20).unwrap();
        assert!(std::sync::Arc::ptr_eq(&other, &found));
    }
}

/// The shader that takes the place of another in memory that nobody watches cannot be kept, and the
/// one before it is not in memory any more.
#[test]
fn a_shader_that_cannot_be_kept_does_not_get_the_code_of_the_one_before() {
    const CODE: u64 = 0x3_0000;
    const TABLE: u64 = 0x4_0000;
    let mut bus = ResidentTestBus::new(0x10_0000);
    bus.inner.write_bytes(CODE, &shader_with_jump_table(1));
    bus.inner.map_zero(TABLE, 0x20);
    bus.inner.write_words(TABLE + 0x10, &[0, 8, 16, 24]);
    let mut cache = ShaderBytecodeCache::default();
    let mut cbufs = [None; 18];
    cbufs[2] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(TABLE),
        size: 0x20,
    });
    let mut fetch = |bus: &mut ResidentTestBus| {
        let (shader, _) = cache
            .fetch_graphics_with_jump_tables(
                GpuVAddr::new(CODE),
                ShaderStage::Vertex,
                false,
                &cbufs,
                None,
                &DirtySsboIndex::default(),
                bus,
            )
            .unwrap();
        shader
    };
    for value in [1, 2, 3] {
        let code = shader_with_jump_table(value);
        bus.cpu_write(CODE, &code);
        assert_eq!(&fetch(&mut bus)[..code.len()], code);
        bus.untold = CODE..CODE + 1;
    }
}

/// Nothing tells of a store to a page that is not watched yet, so what was read before is no longer
/// what the watch keeps.
#[test]
fn what_a_core_stores_right_before_the_watch_is_read() {
    const CODE: u64 = 0x3_0000;
    const TABLE: u64 = 0x4_0000;
    let mut cbufs = [None; 18];
    cbufs[2] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(TABLE),
        size: 0x20,
    });
    let (old, new) = (shader_with_jump_table(1), shader_with_jump_table(2));
    for (stored, code, last) in [
        ((CODE, new.clone()), &new, 24),
        ((TABLE + 0x1C, 40u32.to_le_bytes().to_vec()), &old, 40),
    ] {
        let mut bus = ResidentTestBus::new(0x10_0000);
        bus.is_watched = true;
        bus.inner.write_bytes(CODE, &old);
        bus.inner.map_zero(TABLE, 0x20);
        bus.inner.write_words(TABLE + 0x10, &[0, 8, 16, 24]);
        bus.store_before_watch = Some(stored);
        let mut cache = ShaderBytecodeCache::default();
        let mut fetch = |bus: &mut ResidentTestBus| {
            let (shader, _) = cache
                .fetch_graphics_with_jump_tables(
                    GpuVAddr::new(CODE),
                    ShaderStage::Vertex,
                    false,
                    &cbufs,
                    None,
                    &DirtySsboIndex::default(),
                    bus,
                )
                .unwrap();
            shader
        };
        // The store may come after the draw that asks here.
        let _ = fetch(&mut bus);
        assert!(bus.store_before_watch.is_none(), "it was stored");
        let shader = fetch(&mut bus);
        assert_eq!(&shader[..code.len()], *code);
        assert_eq!(&shader[code.len() + 12..][..4], &u32::to_le_bytes(last));
    }
}

/// A vertex shader that writes `value` where the first constants say, and has no jump table.
fn shader_that_stores(value: u32) -> Vec<u8> {
    build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[], 0xF, &[]),
        &[
            (0xEF95u64 << 48) | PRED_PT | (255u64 << 8), // LDC.64 R0, c[0][0]
            enc_mov32i(4, value),
            (0xEEDCu64 << 48) | (1u64 << 45) | PRED_PT | 4, // STG.E.U32 [R0], R4
            enc_exit(),
        ],
    )
}

/// Much is written in the 2 MiB around the programs of a scene, which says nothing about them.
#[test]
fn a_pair_of_shaders_is_known_until_a_page_of_its_own_changes() {
    const PROGRAMS: [u64; 2] = [0x3_0000, 0x3_4000];
    const FRAGMENT: u64 = 0x3_8000;
    const ROOT: u64 = 0x4_0000;
    const NEARBY: u64 = 0x4_4000;
    const OUT: u64 = 0x5_0000;
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    bus.is_watched = true;
    for (at, value) in PROGRAMS.into_iter().zip([10, 20]) {
        bus.inner.write_bytes(at, &shader_that_stores(value));
    }
    let header = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let fragment = build_shader_stream(header, &[enc_exit()]);
    bus.inner.write_bytes(FRAGMENT, &fragment);
    bus.inner
        .write_bytes(ROOT, &[OUT.to_le_bytes(), [0; 8]].concat());
    bus.inner.map_zero(NEARBY, 64);
    bus.inner.map_zero(OUT, 64);

    let program = |at: u64| Maxwell3dShaderProgramSnapshot {
        enabled: true,
        offset: 0,
        gpu_va: GpuVAddr::new(at),
    };
    let mut cmd = sample_draw_snapshot(Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(0x20_0000),
        width: 16,
        height: 4,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(0x20_0000), ByteLen::new(64)).unwrap(),
    });
    cmd.rt0 = None;
    cmd.render_targets.clear();
    cmd.zeta = None;
    cmd.rasterize_enable = false;
    cmd.fragment_program = program(FRAGMENT);
    cmd.const_buffers[0][0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(ROOT),
        size: 16,
    });
    cmd.vertex_streams = Vec::new();
    cmd.vertex_attribs = Vec::new();
    cmd.vertex_count = 3;

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        residency_mode: GpuResidencyMode::Resident,
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    // Without a number of the state, so that only the pair is kept from one draw to the next.
    let mut draw = |sink: &mut VkMaxwell3dSink, bus: &mut ResidentTestBus, which: usize| {
        cmd.vertex_program = program(PROGRAMS[which]);
        sink.draw_with_state_epoch(&cmd, 0, bus).unwrap();
        sink.flush_dirty_ssbos(bus).unwrap();
        u32::from_le_bytes(bus.inner.read_bytes(OUT, 4).try_into().unwrap())
    };
    // What the card can do is known after the first draw, and changes the shaders.
    for which in [0, 0, 1] {
        draw(&mut sink, &mut bus, which);
    }
    assert_eq!(sink.data.draw_shaders_cache.len(), 2);

    // Whoever does not know the pair has to read the program again.
    for at in PROGRAMS {
        sink.data.shader_bytecode_cache.forget(at);
    }
    bus.counted = PROGRAMS[0]..FRAGMENT;
    for (which, value) in [(0, 10), (1, 20), (0, 10)] {
        bus.cpu_write(NEARBY, &[1; 64]);
        assert_eq!(draw(&mut sink, &mut bus, which), value);
    }
    assert_eq!(bus.counted_reads, 0);

    bus.cpu_write(PROGRAMS[0], &shader_that_stores(30));
    assert_eq!(draw(&mut sink, &mut bus, 0), 30);
    assert_ne!(bus.counted_reads, 0);
    // Also the page of the other shader of the pair.
    let kept = sink.data.draw_shaders_cache.values_mut();
    let mut kept: Vec<_> = kept.filter(|pair| pair.vs_va == PROGRAMS[0]).collect();
    assert_eq!(kept.len(), 1);
    assert!(kept[0].has_same_pages(&bus));
    bus.cpu_write(FRAGMENT, &fragment);
    assert!(!kept[0].has_same_pages(&bus));

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0, "{:?}", report.messages);
}

/// The pages of a program are watched since it was read. If somebody wrote there, whoever watches
/// them again would take them for the program that was read before.
#[test]
fn the_pages_of_a_program_are_watched_only_when_it_is_read() {
    const CODE: u64 = 0x3_0000;
    let mut bus = ResidentTestBus::new(0x10_0000);
    bus.is_watched = true;
    bus.inner.write_bytes(CODE, &shader_that_stores(1));
    bus.inner.map_zero(CODE + 0x1000, 64);
    let mut cache = ShaderBytecodeCache::default();
    let read = |cache: &mut ShaderBytecodeCache, bus: &mut ResidentTestBus| {
        let (va, dirty) = (GpuVAddr::new(CODE), DirtySsboIndex::default());
        let cbufs = [None; 18];
        cache
            .fetch_graphics_with_jump_tables(
                va,
                ShaderStage::Vertex,
                false,
                &cbufs,
                None,
                &dirty,
                bus,
            )
            .unwrap();
    };
    let pages = |cache: &mut ShaderBytecodeCache, bus: &mut ResidentTestBus, stage| {
        cache.watched_pages(GpuVAddr::new(CODE), stage, false, bus)
    };
    assert!(pages(&mut cache, &mut bus, ShaderStage::Vertex).is_empty());
    read(&mut cache, &mut bus);
    let watches = bus.arm_calls;
    assert_ne!(watches, 0);
    bus.cpu_write(CODE + 0x1000, &[1; 64]);
    let first = pages(&mut cache, &mut bus, ShaderStage::Vertex);
    assert_eq!((first.len(), bus.arm_calls), (1, watches));
    assert!(pages(&mut cache, &mut bus, ShaderStage::Fragment).is_empty());

    bus.cpu_write(CODE, &shader_that_stores(2));
    assert!(pages(&mut cache, &mut bus, ShaderStage::Vertex).is_empty());
    assert_eq!(bus.arm_calls, watches);
    assert!(
        cache
            .cached_meta(GpuVAddr::new(CODE), ShaderStage::Vertex, false)
            .is_none()
    );
    read(&mut cache, &mut bus);
    let second = pages(&mut cache, &mut bus, ShaderStage::Vertex);
    assert_eq!(second.len(), 1);
    assert_ne!(first, second);
}

/// What was worked out for a draw is used again when its state comes back. The programs and their
/// jump tables are no part of the state, so they may be others by then.
#[test]
fn a_draw_state_that_comes_back_is_drawn_with_the_programs_and_tables_of_now() {
    const PROGRAMS: [u64; 2] = [0x3_0000, 0x3_4000];
    const FRAGMENT: u64 = 0x3_8000;
    const ROOT: u64 = 0x4_0000;
    const TABLES: [u64; 2] = [0x4_4000, 0x4_8000];
    const OUT: u64 = 0x5_0000;
    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    for (at, value) in PROGRAMS.into_iter().zip([10, 20]) {
        bus.inner.write_bytes(at, &shader_with_jump_table(value));
    }
    let header = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let fragment = build_shader_stream(header, &[enc_exit()]);
    bus.inner.write_bytes(FRAGMENT, &fragment);
    bus.inner
        .write_bytes(ROOT, &[OUT.to_le_bytes(), [0; 8]].concat());
    for (at, first) in TABLES.into_iter().zip([0, 32]) {
        bus.inner.map_zero(at, 0x20);
        bus.inner.write_words(at + 0x10, &[first, 32, 32, 32]);
    }
    bus.inner.map_zero(OUT, 64);

    let program = |at: u64| Maxwell3dShaderProgramSnapshot {
        enabled: true,
        offset: 0,
        gpu_va: GpuVAddr::new(at),
    };
    let buffer = |at: u64, size: u32| {
        let address = GpuVAddr::new(at);
        Some(Maxwell3dConstBufferBinding { address, size })
    };
    let mut cmd = sample_draw_snapshot(Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(0x20_0000),
        width: 16,
        height: 4,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(0x20_0000), ByteLen::new(64)).unwrap(),
    });
    cmd.rt0 = None;
    cmd.render_targets.clear();
    cmd.zeta = None;
    cmd.rasterize_enable = false;
    cmd.fragment_program = program(FRAGMENT);
    cmd.const_buffers[0][0] = buffer(ROOT, 16);
    cmd.vertex_streams = Vec::new();
    cmd.vertex_attribs = Vec::new();
    cmd.vertex_count = 3;

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        residency_mode: GpuResidencyMode::Resident,
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let mut draw = |sink: &mut VkMaxwell3dSink, bus: &mut ResidentTestBus, state, which, table| {
        cmd.vertex_program = program(PROGRAMS[which]);
        cmd.const_buffers[0][2] = buffer(TABLES[table], 0x20);
        sink.draw_with_state_epoch(&cmd, state, bus).unwrap();
    };
    let written = |sink: &mut VkMaxwell3dSink, bus: &mut ResidentTestBus| {
        sink.flush_dirty_ssbos(bus).unwrap();
        u32::from_le_bytes(bus.inner.read_bytes(OUT, 4).try_into().unwrap())
    };
    let worked_out = |sink: &mut VkMaxwell3dSink, state| {
        let kept = sink.data.draw_preambles.take(state).unwrap();
        let payload = kept.payload.clone().unwrap();
        sink.data.keep_draw_preamble(kept);
        payload
    };

    // What the card can do is known after the first draw, and changes the shaders. The first one
    // that writes the buffer after it was read also counts as a write to memory.
    draw(&mut sink, &mut bus, 9, 0, 0);
    draw(&mut sink, &mut bus, 9, 0, 0);
    draw(&mut sink, &mut bus, 1, 0, 0);
    let first = worked_out(&mut sink, 1);
    draw(&mut sink, &mut bus, 2, 1, 0);
    draw(&mut sink, &mut bus, 1, 0, 0);
    let again = worked_out(&mut sink, 1);
    assert!(std::sync::Arc::ptr_eq(&first, &again));
    assert_eq!(written(&mut sink, &mut bus), 10);

    // Another table is another shader, for a state that was there and for new ones.
    for (state, which, table, want) in [
        (2, 1, 0, 20),
        (2, 1, 1, 21),
        (2, 1, 0, 20),
        (3, 1, 1, 21),
        (4, 1, 0, 20),
    ] {
        draw(&mut sink, &mut bus, state, which, table);
        assert_eq!(
            written(&mut sink, &mut bus),
            want,
            "state {state}, table {table}"
        );
    }
    // Nothing is written between these two. The shader of the second table does not know where the
    // first one goes.
    for (before, state) in [(5, 5), (6, 7)] {
        draw(&mut sink, &mut bus, 9, 1, 0);
        draw(&mut sink, &mut bus, before, 0, 1);
        draw(&mut sink, &mut bus, state, 0, 0);
        assert_eq!(written(&mut sink, &mut bus), 10, "state {state}");
    }

    // The shaders of a draw that cannot be kept are not taken for those of the draw before it.
    draw(&mut sink, &mut bus, 10, 0, 0);
    sink.data.shader_bytecode_cache.forget(FRAGMENT);
    bus.untold = FRAGMENT..FRAGMENT + 1;
    draw(&mut sink, &mut bus, 11, 0, 1);
    bus.untold = 0..0;
    draw(&mut sink, &mut bus, 11, 0, 0);
    assert_eq!(written(&mut sink, &mut bus), 10);

    bus.cpu_write(PROGRAMS[0], &shader_with_jump_table(30));
    draw(&mut sink, &mut bus, 1, 0, 0);
    assert_eq!(written(&mut sink, &mut bus), 30);

    // Raw GMMU epoch change without invalidation keeps the preamble payload and caches the new raw
    // epoch; an actual mapping invalidation misses and rebuilds the preamble payload.
    // Warm twice so the SSBO producer mark from the first post-readback draw does not bump epochs.
    draw(&mut sink, &mut bus, 1, 0, 0);
    draw(&mut sink, &mut bus, 1, 0, 0);
    let before = worked_out(&mut sink, 1);
    bus.mapping_gen += 1;
    draw(&mut sink, &mut bus, 1, 0, 0);
    let kept = sink.data.draw_preambles.take(1).unwrap();
    assert_eq!(
        kept.last_raw_gmmu,
        Some(bus.mapping_gen + bus.moved_mappings)
    );
    assert!(std::sync::Arc::ptr_eq(
        &before,
        kept.payload.as_ref().unwrap()
    ));
    sink.data.keep_draw_preamble(kept);

    bus.moved_mappings += 1;
    draw(&mut sink, &mut bus, 1, 0, 0);
    let after = worked_out(&mut sink, 1);
    assert!(!std::sync::Arc::ptr_eq(&before, &after));

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0, "{:?}", report.messages);
    assert_eq!(report.warning_count, 0, "{:?}", report.messages);
}
