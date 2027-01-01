//! The services in a save state (`docs/architecture.md` §9.2).
//!
//! A session has any number of open service objects, each behind a `Box<dyn ServiceHandler>`. The
//! file has the name of the type in front of each, and [`load_service`] finds the type by it. What
//! the objects share is in [`ServiceSet`], which is filled first: an object that is read afterwards
//! finds the same parts ([`viberden_state::SaveShared`]).

use std::ops::ControlFlow;
use std::sync::PoisonError;
use std::time::{Duration, Instant};

use viberden_state::{SaveState, StateError, StateReader, StateWriter};

use super::{IpcRouter, RefCountedHandler, ServiceHandler};
use crate::services::fsp_srv::FileSystemProxy;
use crate::services::stubs::DECLARED_SERVICES;
use crate::services::vi::PREPOPULATED_DISPLAYS;
use crate::services::{ServiceSet, deadline_after};

/// Longest wait for the frames on their way to the screen.
const FRAMES_LIMIT: Duration = Duration::from_secs(5);

/// Puts the service in the save state. Belongs into its `impl ServiceHandler`, and the type into
/// the list of [`load_service`]. Without it a session that has one open cannot be saved, and the
/// error names the interface.
macro_rules! saved_service {
    ($name:ident) => {
        fn save_state(
            &self,
            w: &mut viberden_state::StateWriter,
        ) -> Result<(), viberden_state::StateError> {
            w.put_len(stringify!($name).len());
            w.put_bytes(stringify!($name).as_bytes());
            viberden_state::SaveState::save(self, w)
        }
    };
}
pub(crate) use saved_service;

macro_rules! service_types {
    ($($module:ident)::+; $($rest:tt)*) => { compile_error!("list full paths") };
    ($($path:path,)*) => {
        /// The types that [`load_service`] knows, by the last part of their paths.
        #[cfg(test)]
        const SERVICE_TYPES: &[&str] = &[$(stringify!($path)),*];

        /// Reads the service that [`ServiceHandler::save_state`] wrote.
        pub(crate) fn load_service(
            r: &mut StateReader<'_>,
        ) -> Result<Box<dyn ServiceHandler>, StateError> {
            let name = String::load(r)?;
            $(
                if stringify!($path).rsplit("::").next().map(str::trim) == Some(name.as_str()) {
                    let mut service = <$path as SaveState>::load(r)?;
                    service.state_loaded();
                    return Ok(Box::new(service));
                }
            )*
            Err(StateError::Unsupported(format!("the service {name}")))
        }
    };
}

service_types! {
    crate::ipc::sm::SmUserInterface,
    crate::services::acc::AccAsyncContext,
    crate::services::acc::AccountService,
    crate::services::acc::ManagerForApplication,
    crate::services::acc::ManagerForSystemService,
    crate::services::acc::ProfileService,
    crate::services::aoc::AddOnContentManager,
    crate::services::aoc::PurchaseEventManager,
    crate::services::applet::AllSystemAppletProxiesService,
    crate::services::applet::AppletStorage,
    crate::services::applet::ApplicationFunctions,
    crate::services::applet::ApplicationProxy,
    crate::services::applet::ApplicationProxyService,
    crate::services::applet::AudioController,
    crate::services::applet::CommonStateGetter,
    crate::services::applet::DisplayController,
    crate::services::applet::EmptyAppletSubInterface,
    crate::services::applet::GraphicsScalingParametersFunctions,
    crate::services::applet::LibraryAppletAccessor,
    crate::services::applet::LibraryAppletCreator,
    crate::services::applet::LockAccessor,
    crate::services::applet::PerformanceFunctions,
    crate::services::applet::ProcessWindingController,
    crate::services::applet::SelfController,
    crate::services::applet::StorageAccessor,
    crate::services::applet::TransferStorageAccessor,
    crate::services::applet::WindowController,
    crate::services::audio::AudioControllerService,
    crate::services::audio::AudioDevice,
    crate::services::audio::AudioIn,
    crate::services::audio::AudioInManager,
    crate::services::audio::AudioOut,
    crate::services::audio::AudioOutManager,
    crate::services::audio::AudioRenderer,
    crate::services::audio::AudioRendererManager,
    crate::services::audio::NativeAudioManager,
    crate::services::audio::Nx2AudioDeviceManagerService,
    crate::services::audio::Nx2AudioSoundMixerService,
    crate::services::audio::Nx2AudioVirtualDeviceManager,
    crate::services::audio::Nx2SysmixStreamSession,
    crate::services::audio::Nx2SysmixUserSession,
    crate::services::bcat::BcatService,
    crate::services::bcat::BcatServiceCreator,
    crate::services::bcat::DeliveryCacheDirectoryService,
    crate::services::bcat::DeliveryCacheFileService,
    crate::services::bcat::DeliveryCacheProgressService,
    crate::services::bcat::DeliveryCacheStorageService,
    crate::services::bsd::BsdService,
    crate::services::bt::BluetoothUser,
    crate::services::btm::BtmUser,
    crate::services::btm::BtmUserCore,
    crate::services::caps::AlbumAccessorService,
    crate::services::caps::AlbumApplicationService,
    crate::services::caps::AlbumControlService,
    crate::services::caps::DecoderControlService,
    crate::services::caps::ScreenShotApplicationService,
    crate::services::caps::ScreenShotControlService,
    crate::services::caps::ScreenShotService,
    crate::services::csrng::CsrngService,
    crate::services::fatal::FatalPrivateService,
    crate::services::fatal::FatalService,
    crate::services::friend::FriendNotificationService,
    crate::services::friend::FriendService,
    crate::services::friend::FriendServiceCreator,
    crate::services::fsp_srv::DirectoryHandle,
    crate::services::fsp_srv::FileHandle,
    crate::services::fsp_srv::FileSystem,
    crate::services::fsp_srv::FileSystemProxy,
    crate::services::fsp_srv::MultiCommitManager,
    crate::services::fsp_srv::SaveDataInfoReader,
    crate::services::fsp_srv::SaveDataTransferProhibiter,
    crate::services::fsp_srv::StorageHandle,
    crate::services::graphics_supervisor::CameraContext,
    crate::services::graphics_supervisor::EventSupervisor,
    crate::services::graphics_supervisor::GpuSession,
    crate::services::graphics_supervisor::GpuWorker,
    crate::services::graphics_supervisor::GraphicsSupervisor,
    crate::services::graphics_supervisor::NativeSession1121,
    crate::services::graphics_supervisor::SyncpointSupervisor,
    crate::services::graphics_supervisor::Vi2Session,
    crate::services::graphics_supervisor::VideoContext,
    crate::services::graphics_supervisor::VideoCodec,
    crate::services::hid::ActiveVibrationDeviceList,
    crate::services::hid::AppletResource,
    crate::services::hid::HidServer,
    crate::services::hwopus::HardwareOpusDecoder,
    crate::services::hwopus::HardwareOpusDecoderManager,
    crate::services::irs::IrsService,
    crate::services::ldn::LdnClientProcessMonitor,
    crate::services::ldn::LdnMonitorService,
    crate::services::ldn::LdnMonitorServiceCreator,
    crate::services::ldn::LdnSystemServiceCreator,
    crate::services::ldn::LdnUserServiceCreator,
    crate::services::ldn::SystemLocalCommunicationService,
    crate::services::ldn::UserLocalCommunicationService,
    crate::services::lm::LogManager,
    crate::services::lm::Logger,
    crate::services::mii::MiiDatabaseService,
    crate::services::mii::MiiImageDatabaseService,
    crate::services::mii::MiiStaticService,
    crate::services::mm::MmUser,
    crate::services::nfp::NfcAm,
    crate::services::nfp::NfcAmManager,
    crate::services::nfp::NfcSystem,
    crate::services::nfp::NfcSystemManager,
    crate::services::nfp::NfcUser,
    crate::services::nfp::NfcUserManager,
    crate::services::nfp::NfpDebug,
    crate::services::nfp::NfpDebugManager,
    crate::services::nfp::NfpSystem,
    crate::services::nfp::NfpSystemManager,
    crate::services::nfp::NfpUser,
    crate::services::nfp::NfpUserManager,
    crate::services::ngc::ChatUserLayoutCustomizationShimScopedObject,
    crate::services::ngc::ChatUserSelectiveTalkShimScopedObject,
    crate::services::ngc::ChatUserService,
    crate::services::ngc::ChatUserShimScopedObject,
    crate::services::ngc::ChatVirtualCameraShimScopedObject,
    crate::services::ngc::NgcService,
    crate::services::ngc::NgctService,
    crate::services::ngc::StplSystemService,
    crate::services::ngc::StplSystemShimScopedObject,
    crate::services::ngc::StplUserService,
    crate::services::ngc::StplUserShimScopedObject,
    crate::services::nifm::NifmGeneralService,
    crate::services::nifm::NifmRequest,
    crate::services::nifm::NifmStaticService,
    crate::services::nim::EnsureNetworkClockAvailabilityService,
    crate::services::nim::NimEcaService,
    crate::services::nim::NtcStaticService,
    crate::services::nim::ShopServiceAccessServer,
    crate::services::nim::ShopServiceAccessor,
    crate::services::nim::ShopServiceAsync,
    crate::services::nsd::NsdManager,
    crate::services::nvdrv::NvDrvService,
    crate::services::nvdrv::NvMempService,
    crate::services::olsc::OlscDaemonController,
    crate::services::olsc::OlscRemoteStorageController,
    crate::services::olsc::OlscServiceForApplication,
    crate::services::olsc::OlscServiceForSystemService,
    crate::services::olsc::OlscTransferTaskListController,
    crate::services::pctl::ParentalControlService,
    crate::services::pctl::ParentalControlServiceFactory,
    crate::services::pl::SharedFontManager,
    crate::services::ptm::PsmManuService,
    crate::services::ptm::PsmServer,
    crate::services::ptm::PsmSession,
    crate::services::ro::RoDebugMonitorService,
    crate::services::ro::RoService,
    crate::services::set::SettingsServer,
    crate::services::set::SystemSettingsServer,
    crate::services::sfdnsres::SfdnsresService,
    crate::services::spl::SplService,
    crate::services::ssl::SslConnection,
    crate::services::ssl::SslContext,
    crate::services::ssl::SslService,
    crate::services::stubs::ApmManager,
    crate::services::stubs::ApmSession,
    crate::services::stubs::ApmSysManager,
    crate::services::telemetry::ContextRegistrar,
    crate::services::telemetry::EctxApplicationWriterService,
    crate::services::telemetry::EctxReaderService,
    crate::services::telemetry::EctxWriterService,
    crate::services::telemetry::ErrorReportContextService,
    crate::services::telemetry::ErrorReportSessionService,
    crate::services::telemetry::PlayReportService,
    crate::services::time::SteadyClock,
    crate::services::time::SystemClock,
    crate::services::time::TimeStaticService,
    crate::services::time::TimeZoneService,
    crate::services::vi::ApplicationDisplayService,
    crate::services::vi::HosBinderDriver,
    crate::services::vi::ManagerDisplayService,
    crate::services::vi::SystemDisplayService,
    crate::services::vi::ViRootService,
}

/// Names that services have beside those of [`DECLARED_SERVICES`].
const OTHER_NAMES: &[&str] = &[
    "acc:u0",
    "acc:u1",
    "am::IDebugFunctions",
    "aud:u",
    "audctl",
    "audout:u",
    "audren:u",
    "bsd:s",
    "bsd:u",
    "lm",
    "nsd:a",
    "nvdrv:gsv",
    "pctl",
    "pctl:a",
    "pctl:r",
    "pctl:s",
    "sm:",
    "ssl:s",
    "stpl:sys",
    "stpl:u",
];

/// The texts that a field of a service can hold.
fn known_names() -> Vec<&'static str> {
    let services = DECLARED_SERVICES.iter().map(|service| service.name);
    let displays = PREPOPULATED_DISPLAYS.iter().map(|&(_, name)| name);
    (services.chain(displays))
        .chain(OTHER_NAMES.iter().copied())
        .collect()
}

impl SaveState for RefCountedHandler {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        let handler = (self.handler.as_ref()).ok_or_else(|| {
            StateError::Unsupported("a service in the middle of a call".to_owned())
        })?;
        w.put_u32(self.refcount);
        handler.save_state(w)
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        Ok(Self {
            refcount: r.get_u32()?,
            handler: Some(load_service(r)?),
        })
    }
}

fn proxy_of(service: &dyn ServiceHandler) -> Result<&FileSystemProxy, StateError> {
    (service.as_any())
        .and_then(|any| any.downcast_ref())
        .ok_or(StateError::MissingHost("fsp-srv"))
}

impl IpcRouter {
    fn service_set(&self) -> Result<&ServiceSet, StateError> {
        (self.services.as_ref()).ok_or(StateError::MissingHost("the services of the session"))
    }

    /// A fresh `fsp-srv`, which holds what the open ones share.
    fn file_services(&self) -> Result<Box<dyn ServiceHandler>, StateError> {
        self.registry
            .create("fsp-srv")
            .ok_or(StateError::MissingHost("fsp-srv"))
    }

    /// Writes every open service with what they share. The guest and the GPU stand still.
    pub fn save_state(&self, w: &mut StateWriter) -> Result<(), StateError> {
        if self.pending_stop_request.is_some() {
            return Err(StateError::Unsupported(
                "a session that is ending".to_owned(),
            ));
        }
        w.know_names(&known_names());
        self.service_set()?.save(w)?;
        w.at_field("the SD card");
        self.sd_fs.save_state(w)?;
        w.at_field("the file services");
        proxy_of(self.file_services()?.as_ref())?.save_shared_state(w)?;
        self.handlers.save(w)?;
        self.domains.save(w)?;
        self.sessions.save(w)?;
        self.registry.dynamic_services.save(w)?;
        let names: Vec<String> = self.registry.factories.keys().cloned().collect();
        names.save(w)?;
        w.at_field("hid_shared_memory_paddr");
        self.hid_shared_memory_paddr.save(w)?;
        self.time_shared_memory_paddr.save(w)?;
        w.at_field("storage_free_tick");
        self.storage_free_tick.save(w)?;
        w.at_field("video_waits");
        self.video_waits.save(w)
    }

    /// Has every service stop, or go on with, what it does beside the calls of the guest.
    pub fn stand_still(&self, still: bool) {
        if still {
            self.finish_frames();
        }
        let _ = self.handlers.try_for_each(|_, entry| {
            if let Some(handler) = &entry.handler {
                handler.stand_still(still);
            }
            ControlFlow::<()>::Continue(())
        });
    }

    /// Waits for the thread that shows the frames. Nothing in the file says that a thread of the guest
    /// waits for one of them, and the program that loads it has none to show.
    fn finish_frames(&self) {
        let (Some(vi), Some(notify)) = (&self.vi_state, &self.nvdrv_syncpoint_notify) else {
            return;
        };
        let (shown, last) = {
            let vi = vi.lock().unwrap_or_else(PoisonError::into_inner);
            (vi.frames_shown(), vi.total_queued_frames())
        };
        let deadline = deadline_after(FRAMES_LIMIT);
        loop {
            let seen = notify.generation();
            let left = deadline.saturating_duration_since(Instant::now());
            if shown.has(last) || left.is_zero() {
                return;
            }
            notify.wait_for_change(seen, Some(left));
        }
    }

    /// Replaces the services of a session that has not run yet by those in the file.
    pub fn restore_state(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        r.know_names(&known_names());
        (self.services.as_mut())
            .ok_or(StateError::MissingHost("the services of the session"))?
            .restore_with_the_host(r)?;
        self.sd_fs.restore_state(r)?;
        proxy_of(self.file_services()?.as_ref())?.restore_shared_state(r)?;
        self.handlers.restore(r)?;
        self.domains.restore(r)?;
        self.sessions = SaveState::load(r)?;
        self.registry.dynamic_services = SaveState::load(r)?;
        let names = Vec::<String>::load(r)?;
        self.registry
            .factories
            .retain(|name, _| names.contains(name));
        self.hid_shared_memory_paddr = SaveState::load(r)?;
        self.time_shared_memory_paddr = SaveState::load(r)?;
        self.storage_free_tick = SaveState::load(r)?;
        self.video_waits = SaveState::load(r)?;
        self.last_polled_syncpoint_gen = 0;
        Ok(())
    }
}
