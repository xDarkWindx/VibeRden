//! A session whose guest cores are cores of the host (`--cpu nce`, `viberden-cpu-nce`).

use std::sync::{Arc, Mutex, PoisonError};

use viberden_cpu_nce::{NceA64, NceCounters, NceStats};
use viberden_hos::page_table::{HOS_ASLR_START_39, HOS_VA_LIMIT_39};
use viberden_host_mem::{DeviceMemory, NATIVE_GUEST_END, NATIVE_GUEST_START};
use viberden_hw_spec::PlatformFacts;
use viberden_memory_model::PageRewatchConfig;
use viberden_policy::PageRewatchMode;

use super::{
    BootHostResources, GuestBackendRunOutput, GuestImage, ResolvedRunConfig, RunArgs,
    SingleCpuRuntimeOptions, VirtualSdFs, create_host_memory_with_arena,
    execute_multicore_cpu_on_host_with_resources, prepare_guest_memory, run_on_multicore_host,
};

// What the kernel hands out has to be what the arena covers.
const _: () = assert!(HOS_ASLR_START_39 == NATIVE_GUEST_START);
const _: () = assert!(HOS_VA_LIMIT_39 == NATIVE_GUEST_END);

pub(super) fn run(
    args: &RunArgs,
    resolved: &ResolvedRunConfig,
    image: &GuestImage<'_>,
    dram_bytes: u64,
    sd_fs: Box<dyn VirtualSdFs>,
    resources: BootHostResources<'_>,
    runtime: SingleCpuRuntimeOptions<'_>,
) -> Result<GuestBackendRunOutput, String> {
    let rewatch = match resolved.policies.page_rewatch_mode() {
        PageRewatchMode::Always => PageRewatchConfig::Always,
        PageRewatchMode::Learned => PageRewatchConfig::Learned {
            promote_after_consecutive_frames: 3,
            demote_after_quiet_frames: 16,
        },
    };
    let core_count = PlatformFacts::for_platform(resolved.platform)
        .application_cores
        .max(1);
    let log = runtime.session_log.clone();
    let counters: Mutex<Vec<Arc<NceCounters>>> = Mutex::default();
    let host = create_host_memory_with_arena(
        dram_bytes,
        rewatch,
        core_count,
        DeviceMemory::new_shared_for_native_code,
    )?;
    let outcome = run_on_multicore_host(host, core_count, |host| {
        prepare_guest_memory(host, &resolved.policies)?;
        // The exclusive accesses of the guest are those of the host.
        host.set_fastmem_inline_exclusives(true);
        let arena = (host.fastmem_arena().cloned())
            .ok_or_else(|| String::from("`--cpu nce` needs the memory of the guest mapped"))?;
        execute_multicore_cpu_on_host_with_resources(
            host,
            image,
            resolved.platform,
            resolved.dram_layout,
            &resolved.policies,
            args.argv.as_deref(),
            None,
            0,
            sd_fs,
            resources,
            runtime,
            |_, cores| {
                let cores: Vec<_> = (0..cores)
                    .map(|_| NceA64::new(Arc::clone(&arena)))
                    .collect();
                let mut counters = counters.lock().unwrap_or_else(PoisonError::into_inner);
                counters.extend(cores.iter().map(NceA64::counters));
                Ok(cores)
            },
        )
    });
    let counters = counters
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner);
    let stats: NceStats = counters.iter().map(|core| core.stats()).sum();
    let host_threads: Vec<_> = (counters.iter().filter_map(|core| core.host_thread()))
        .map(|thread| format!("[{thread}]"))
        .collect();
    if let Some(log) = log
        && let Ok(mut log) = log.lock()
    {
        let NceStats {
            entries,
            code_pieces,
            traps,
            accesses,
            exclusives,
            calls,
        } = stats;
        log.write_config_line(&format!(
            "[Stop] nce: entries={entries} code_pieces={code_pieces} traps={traps} accesses={accesses} exclusives={exclusives} calls={calls} host_threads={}",
            host_threads.join(" ")
        ))?;
    }
    let ((report, gpu_exec_diag, service_diag), fastmem_diag, producer_access_diag) = outcome?;
    Ok(GuestBackendRunOutput {
        report,
        gpu_exec_diag,
        service_diag,
        verify_ok: false,
        fastmem_diag: Some(fastmem_diag),
        producer_access_diag: Some(producer_access_diag),
    })
}
