//! What a session tells of memory that a game uses without having mapped it
//! (`unmapped_access=zero`): a line in the log while it runs, and the counters of its health.

use std::sync::{Arc, Mutex, Weak};

use viberden_host_mem::UnmappedAccessSink;

use crate::control_server::LiveControlMetrics;
use crate::session_log::{HealthSummary, SessionLogWriter};

const CATEGORY: &str = "unmapped_access";

/// Writes each access that passed to the log of the session, and counts it for who watches it live.
pub(crate) fn sink(
    log: Option<&Arc<Mutex<SessionLogWriter>>>,
    live: Option<Arc<LiveControlMetrics>>,
) -> UnmappedAccessSink {
    let log = log.map(Arc::downgrade);
    Box::new(move |fault| {
        if let Some(live) = &live {
            live.record_unmapped_fault();
        }
        let log = log.as_ref().and_then(Weak::upgrade);
        let Some(mut writer) = log.as_ref().and_then(|log| log.lock().ok()) else {
            return;
        };
        let detail = format!(
            "{:?} of {} at 0x{:x} passed as zeros, where a console ends the game",
            fault.access,
            fault.size,
            fault.addr.get(),
        );
        // The player may close the app by force: what is not in the file by then is lost.
        if let Err(err) = writer
            .record_critical_error(CATEGORY, &detail)
            .and_then(|()| writer.flush())
        {
            writer.record_deferred_error(err);
        }
    })
}

/// A session that let such accesses pass is as little of a measure as one that they ended.
pub(crate) fn count_in_health(health: &mut HealthSummary, writer: &SessionLogWriter) {
    let passed = writer.errors_of(CATEGORY);
    health.unmapped_faults = health.unmapped_faults.saturating_add(passed);
    health.benchmark_valid &= passed == 0;
}
