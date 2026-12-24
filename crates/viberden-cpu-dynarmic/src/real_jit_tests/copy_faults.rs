//! Byte copies that the fast image makes sixteen bytes at a time, into a page that refuses them.

use viberden_host_mem::VmProtect;

use super::guest_ram::GuestRam;
use super::*;

/// A block that is left out of the translations because an access of it faulted must not stay the
/// target of the ones translated with it.
#[test]
fn a_copy_goes_on_after_a_fault_took_its_translation_away() {
    let ram = GuestRam::new(1);
    let bytes: [u8; 1000] = std::array::from_fn(|i| i.to_le_bytes()[0] ^ 0x5A);
    ram.write(ram.data(), &bytes);
    ram.write_code(
        ram.code(),
        &[
            0x3840_1429, // 1: ldrb w9, [x1], #1
            0xF100_0442, // subs x2, x2, #1
            0x3800_1509, // strb w9, [x8], #1
            0x54FF_FFA1, // b.ne 1b
            0xD420_0840, // brk #0x42
        ],
    );
    let image = load_real_fast_image();
    let monitor = ExclusiveMonitor::new(image.clone(), 1).unwrap();
    let mut config = base_config(&monitor, 0);
    config.fastmem_fault_site_mode = FastmemFaultSiteMode::Recompile as u8;
    let mut core = ram.core(&image, &monitor, &config, CoreExecutionMode::Exact);
    let mut env = ram.env(0);
    // As the memory model does for a page whose writes it wants to see.
    ram.arena
        .protect_range(ram.more_data(), ram.part, VmProtect::ReadOnly)
        .unwrap();
    let mut ctx = CpuContext {
        pc: GuestVAddr::new(ram.code()),
        ..CpuContext::default()
    };
    ctx.x[1] = ram.data();
    ctx.x[2] = 1000;
    ctx.x[8] = ram.more_data();
    core.set_context(&ctx).unwrap();
    let halt = core.run(&mut env);
    assert!(
        matches!(halt, HaltReason::Breakpoint { imm: 0x42, .. }),
        "{halt:?}, {} bytes left",
        core.context().unwrap().x[2]
    );
    assert_eq!(ram.read::<1000>(ram.more_data()), bytes);
    drop((env, core));
    ram.close();
}
