//! Declarative HOS service, interface, and CMIF/TIPC command catalog.
//!
//! Pure, zero-allocation static lookup tables used by `viberden-hos` (service gap reporting and
//! dispatch validation) and `viberden-cli inspect` (NPDM SAC classification).
//!
//! All tables are strictly sorted in ascending order (`SERVICES` by `name`, `INTERFACES` by
//! `interface`, and each `commands` slice by `cmd_id`) to support `O(log N)` binary search without
//! heap allocation.

/// Single CMIF or TIPC command entry within a HOS interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CommandCatalogEntry {
    /// Numeric command identifier.
    pub cmd_id: u32,
    /// Canonical HOS command name.
    pub name: &'static str,
}

/// Declarative command table for a single HOS interface (root service or sub-interface).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InterfaceCatalogEntry {
    /// Canonical interface identifier (e.g. `"fsp-srv::IFileSystem"`).
    pub interface: &'static str,
    /// Command entries strictly sorted by [`CommandCatalogEntry::cmd_id`].
    pub commands: &'static [CommandCatalogEntry],
}

/// Declarative mapping from a named HOS service (as registered in `sm:`) to its root interface(s).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ServiceCatalogEntry {
    /// Named service identifier (e.g. `"fsp-srv"`, `"time:u"`, `"sm:"`).
    pub name: &'static str,
    /// Primary CMIF root interface in [`INTERFACES`].
    pub root_interface: &'static str,
    /// Optional TIPC interface in [`INTERFACES`] when the service also serves TIPC requests.
    pub tipc_interface: Option<&'static str>,
}

macro_rules! cmd {
    ($id:expr, $name:expr) => {
        CommandCatalogEntry {
            cmd_id: $id,
            name: $name,
        }
    };
}

const AM_APPLICATION_FUNCTIONS_CMDS: &[CommandCatalogEntry] = &[
    cmd!(1, "PopLaunchParameter"),
    cmd!(10, "CreateApplicationAndPushAndRequestToStart"),
    cmd!(11, "CreateApplicationAndPushAndRequestToStartForQuest"),
    cmd!(12, "CreateApplicationAndRequestToStart"),
    cmd!(13, "CreateApplicationAndRequestToStartForQuest"),
    cmd!(
        14,
        "CreateApplicationWithAttributeAndPushAndRequestToStartForQuest"
    ),
    cmd!(
        15,
        "CreateApplicationWithAttributeAndRequestToStartForQuest"
    ),
    cmd!(20, "EnsureSaveData"),
    cmd!(21, "GetDesiredLanguage"),
    cmd!(22, "SetTerminateResult"),
    cmd!(23, "GetDisplayVersion"),
    cmd!(24, "GetLaunchStorageInfoForDebug"),
    cmd!(25, "ExtendSaveData"),
    cmd!(26, "GetSaveDataSize"),
    cmd!(27, "CreateCacheStorage"),
    cmd!(28, "GetSaveDataSizeMax"),
    cmd!(29, "GetCacheStorageMax"),
    cmd!(30, "BeginBlockingHomeButtonShortAndLongPressed"),
    cmd!(31, "EndBlockingHomeButtonShortAndLongPressed"),
    cmd!(32, "BeginBlockingHomeButton"),
    cmd!(33, "EndBlockingHomeButton"),
    cmd!(34, "SelectApplicationLicense"),
    cmd!(35, "GetDeviceSaveDataSizeMax"),
    cmd!(36, "GetLimitedApplicationLicense"),
    cmd!(37, "GetLimitedApplicationLicenseUpgradableEvent"),
    cmd!(40, "NotifyRunning"),
    cmd!(50, "GetPseudoDeviceId"),
    cmd!(60, "SetMediaPlaybackStateForApplication"),
    cmd!(65, "IsGamePlayRecordingSupported"),
    cmd!(66, "InitializeGamePlayRecording"),
    cmd!(67, "SetGamePlayRecordingState"),
    cmd!(68, "RequestFlushGamePlayingMovieForDebug"),
    cmd!(70, "RequestToShutdown"),
    cmd!(71, "RequestToReboot"),
    cmd!(72, "RequestToSleep"),
    cmd!(80, "ExitAndRequestToShowThanksMessage"),
    cmd!(90, "EnableApplicationCrashReport"),
    cmd!(100, "InitializeApplicationCopyrightFrameBuffer"),
    cmd!(101, "SetApplicationCopyrightImage"),
    cmd!(102, "SetApplicationCopyrightVisibility"),
    cmd!(110, "QueryApplicationPlayStatistics"),
    cmd!(111, "QueryApplicationPlayStatisticsByUid"),
    cmd!(120, "ExecuteProgram"),
    cmd!(121, "ClearUserChannel"),
    cmd!(122, "UnpopToUserChannel"),
    cmd!(123, "GetPreviousProgramIndex"),
    cmd!(124, "EnableApplicationAllThreadDumpOnCrash"),
    cmd!(130, "GetGpuErrorDetectedSystemEvent"),
    cmd!(131, "SetDelayTimeToAbortOnGpuError"),
    cmd!(140, "GetFriendInvitationStorageChannelEvent"),
    cmd!(141, "TryPopFromFriendInvitationStorageChannel"),
    cmd!(150, "GetNotificationStorageChannelEvent"),
    cmd!(151, "TryPopFromNotificationStorageChannel"),
    cmd!(160, "GetHealthWarningDisappearedSystemEvent"),
    cmd!(170, "SetHdcpAuthenticationActivated"),
    cmd!(180, "GetLaunchRequiredVersion"),
    cmd!(181, "UpgradeLaunchRequiredVersion"),
    cmd!(190, "SendServerMaintenanceOverlayNotification"),
    cmd!(200, "GetLastApplicationExitReason"),
    cmd!(210, "GetUnknownEvent210"),
    cmd!(220, "Unknown220"),
    cmd!(300, "CreateMovieWriter"),
    cmd!(310, "Unknown310"),
    cmd!(320, "GetScreenShotAndContinuousRecordingInitiallyEnabled"),
    cmd!(321, "Unknown321"),
    cmd!(330, "Unknown330"),
    cmd!(1001, "PrepareForJit"),
];

const AM_APPLICATION_PROXY_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetCommonStateGetter"),
    cmd!(1, "GetSelfController"),
    cmd!(2, "GetWindowController"),
    cmd!(3, "GetAudioController"),
    cmd!(4, "GetDisplayController"),
    cmd!(10, "GetProcessWindingController"),
    cmd!(11, "GetLibraryAppletCreator"),
    cmd!(20, "GetApplicationFunctions"),
    cmd!(40, "GetPerformanceFunctions"),
    cmd!(60, "GetGraphicsScalingParametersFunctions"),
    cmd!(1000, "GetDebugFunctions"),
];

const AM_AUDIO_CONTROLLER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "SetExpectedMasterVolume"),
    cmd!(1, "GetMainAppletExpectedMasterVolume"),
    cmd!(2, "GetLibraryAppletExpectedMasterVolume"),
    cmd!(3, "ChangeMainAppletMasterVolume"),
    cmd!(4, "SetTransparentVolumeRate"),
    cmd!(5, "Unknown5"),
];

const AM_COMMON_STATE_GETTER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetEventHandle"),
    cmd!(1, "ReceiveMessage"),
    cmd!(2, "GetThisAppletKind"),
    cmd!(3, "AllowToEnterSleep"),
    cmd!(4, "DisallowToEnterSleep"),
    cmd!(5, "GetOperationMode"),
    cmd!(6, "GetPerformanceMode"),
    cmd!(7, "GetCradleStatus"),
    cmd!(8, "GetBootMode"),
    cmd!(9, "GetCurrentFocusState"),
    cmd!(10, "RequestToAcquireSleepLock"),
    cmd!(11, "ReleaseSleepLock"),
    cmd!(12, "ReleaseSleepLockTransiently"),
    cmd!(13, "GetAcquiredSleepLockEvent"),
    cmd!(14, "GetWakeupCount"),
    cmd!(15, "Unknown15"),
    cmd!(20, "PushToGeneralChannel"),
    cmd!(30, "GetHomeButtonReaderLockAccessor"),
    cmd!(31, "GetReaderLockAccessorEx"),
    cmd!(32, "GetWriterLockAccessorEx"),
    cmd!(40, "GetCradleFwVersion"),
    cmd!(50, "IsVrModeEnabled"),
    cmd!(51, "SetVrModeEnabled"),
    cmd!(52, "SetLcdBacklighOffEnabled"),
    cmd!(53, "BeginVrModeEx"),
    cmd!(54, "EndVrModeEx"),
    cmd!(55, "IsInControllerFirmwareUpdateSection"),
    cmd!(59, "SetVrPositionForDebug"),
    cmd!(60, "GetDefaultDisplayResolution"),
    cmd!(61, "GetDefaultDisplayResolutionChangeEvent"),
    cmd!(62, "GetHdcpAuthenticationState"),
    cmd!(63, "GetHdcpAuthenticationStateChangeEvent"),
    cmd!(64, "SetTvPowerStateMatchingMode"),
    cmd!(65, "GetApplicationIdByContentActionName"),
    cmd!(66, "SetCpuBoostMode"),
    cmd!(67, "CancelCpuBoostMode"),
    cmd!(68, "GetBuiltInDisplayType"),
    cmd!(80, "PerformSystemButtonPressingIfInFocus"),
    cmd!(90, "SetPerformanceConfigurationChangedNotification"),
    cmd!(91, "GetCurrentPerformanceConfiguration"),
    cmd!(100, "SetHandlingHomeButtonShortPressedEnabled"),
    cmd!(120, "GetAppletLaunchedHistory"),
    cmd!(130, "EnableStartupLogoDisappearedMessage"),
    cmd!(200, "GetOperationModeSystemInfo"),
    cmd!(300, "GetSettingsPlatformRegion"),
    cmd!(
        900,
        "SetRequestExitToLibraryAppletAtExecuteNextProgramEnabled"
    ),
    cmd!(1000, "BeginVrMode3d"),
    cmd!(1001, "EndVrMode3d"),
    cmd!(1002, "IsVrModeEnabled3d"),
];

const AM_DEBUG_FUNCTIONS_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "NotifyMessageToHomeMenuForDebug"),
    cmd!(1, "OpenMainApplication"),
    cmd!(10, "PerformSystemButtonPressing"),
    cmd!(20, "InvalidateTransitionLayer"),
    cmd!(30, "RequestLaunchApplicationWithUserAndArgumentForDebug"),
    cmd!(
        31,
        "RequestLaunchApplicationByApplicationLaunchInfoForDebug"
    ),
    cmd!(40, "GetAppletResourceUsageInfo"),
    cmd!(50, "AddSystemProgramIdAndAppletIdForDebug"),
    cmd!(51, "AddOperationConfirmedLibraryAppletIdForDebug"),
    cmd!(100, "SetCpuBoostModeForApplet"),
    cmd!(101, "CancelCpuBoostModeForApplet"),
    cmd!(110, "PushToAppletBoundChannelForDebug"),
    cmd!(111, "TryPopFromAppletBoundChannelForDebug"),
    cmd!(120, "AlarmSettingNotificationEnableAppEventReserve"),
    cmd!(121, "AlarmSettingNotificationDisableAppEventReserve"),
    cmd!(122, "AlarmSettingNotificationPushAppEventNotify"),
    cmd!(130, "FriendInvitationSetApplicationParameter"),
    cmd!(131, "FriendInvitationClearApplicationParameter"),
    cmd!(132, "FriendInvitationPushApplicationParameter"),
    cmd!(140, "RestrictPowerOperationForSecureLaunchModeForDebug"),
    cmd!(200, "CreateFloatingLibraryAppletAccepterForDebug"),
];

const AM_DISPLAY_CONTROLLER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetLastForegroundCaptureImage"),
    cmd!(1, "UpdateLastForegroundCaptureImage"),
    cmd!(2, "GetLastApplicationCaptureImage"),
    cmd!(3, "GetCallerAppletCaptureImage"),
    cmd!(4, "UpdateCallerAppletCaptureImage"),
    cmd!(5, "GetLastForegroundCaptureImageEx"),
    cmd!(6, "GetLastApplicationCaptureImageEx"),
    cmd!(7, "GetCallerAppletCaptureImageEx"),
    cmd!(8, "TakeScreenShotOfOwnLayer"),
    cmd!(9, "CopyBetweenCaptureBuffers"),
    cmd!(10, "AcquireLastApplicationCaptureBuffer"),
    cmd!(11, "ReleaseLastApplicationCaptureBuffer"),
    cmd!(12, "AcquireLastForegroundCaptureBuffer"),
    cmd!(13, "ReleaseLastForegroundCaptureBuffer"),
    cmd!(14, "AcquireCallerAppletCaptureBuffer"),
    cmd!(15, "ReleaseCallerAppletCaptureBuffer"),
    cmd!(16, "AcquireLastApplicationCaptureBufferEx"),
    cmd!(17, "AcquireLastForegroundCaptureBufferEx"),
    cmd!(18, "AcquireCallerAppletCaptureBufferEx"),
    cmd!(20, "ClearCaptureBuffer"),
    cmd!(21, "ClearAppletTransitionBuffer"),
    cmd!(22, "AcquireLastApplicationCaptureSharedBuffer"),
    cmd!(23, "ReleaseLastApplicationCaptureSharedBuffer"),
    cmd!(24, "AcquireLastForegroundCaptureSharedBuffer"),
    cmd!(25, "ReleaseLastForegroundCaptureSharedBuffer"),
    cmd!(26, "AcquireCallerAppletCaptureSharedBuffer"),
    cmd!(27, "ReleaseCallerAppletCaptureSharedBuffer"),
];

const AM_LIBRARY_APPLET_CREATOR_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "CreateLibraryApplet"),
    cmd!(1, "TerminateAllLibraryApplets"),
    cmd!(2, "AreAnyLibraryAppletsLeft"),
    cmd!(3, "CreateLibraryAppletEx"),
    cmd!(10, "CreateStorage"),
    cmd!(11, "CreateTransferMemoryStorage"),
    cmd!(12, "CreateHandleStorage"),
];

const AM_LOCK_ACCESSOR_CMDS: &[CommandCatalogEntry] = &[
    cmd!(1, "TryLock"),
    cmd!(2, "Unlock"),
    cmd!(3, "GetEvent"),
    cmd!(4, "IsLocked"),
];

const AM_STORAGE_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "Open"), cmd!(1, "OpenTransferStorage")];

const AM_STORAGE_ACCESSOR_CMDS: &[CommandCatalogEntry] =
    &[cmd!(0, "GetSize"), cmd!(10, "Write"), cmd!(11, "Read")];

const AOC_MANAGER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "CountAddOnContentByApplicationId"),
    cmd!(1, "ListAddOnContentByApplicationId"),
    cmd!(2, "CountAddOnContent"),
    cmd!(3, "ListAddOnContent"),
    cmd!(4, "GetAddOnContentBaseIdByApplicationId"),
    cmd!(5, "GetAddOnContentBaseId"),
    cmd!(6, "PrepareAddOnContentByApplicationId"),
    cmd!(7, "PrepareAddOnContent"),
    cmd!(8, "GetAddOnContentListChangedEvent"),
    cmd!(9, "GetAddOnContentLostErrorCode"),
    cmd!(10, "GetAddOnContentListChangedEventWithProcessId"),
    cmd!(11, "NotifyMountAddOnContent"),
    cmd!(12, "NotifyUnmountAddOnContent"),
    cmd!(13, "IsAddOnContentMountedForDebug"),
    cmd!(50, "CheckAddOnContentMountStatus"),
    cmd!(100, "CreateEcPurchasedEventManager"),
    cmd!(101, "CreatePermanentEcPurchasedEventManager"),
];

const SPL_RANDOM_INTERFACE_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "GenerateRandomBytes")];

const AM_SELF_CONTROLLER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "Exit"),
    cmd!(1, "LockExit"),
    cmd!(2, "UnlockExit"),
    cmd!(3, "EnterFatalSection"),
    cmd!(4, "LeaveFatalSection"),
    cmd!(9, "GetLibraryAppletLaunchableEvent"),
    cmd!(10, "SetScreenShotPermission"),
    cmd!(11, "SetOperationModeChangedNotification"),
    cmd!(12, "SetPerformanceModeChangedNotification"),
    cmd!(13, "SetFocusHandlingMode"),
    cmd!(14, "SetRestartMessageEnabled"),
    cmd!(15, "SetScreenShotAppletIdentityInfo"),
    cmd!(16, "SetOutOfFocusSuspendingEnabled"),
    cmd!(17, "SetControllerFirmwareUpdateSection"),
    cmd!(18, "SetRequiresCaptureButtonShortPressedMessage"),
    cmd!(19, "SetAlbumImageOrientation"),
    cmd!(20, "SetDesirableKeyboardLayout"),
    cmd!(21, "GetScreenShotProgramId"),
    cmd!(40, "CreateManagedDisplayLayer"),
    cmd!(41, "IsSystemBufferSharingEnabled"),
    cmd!(42, "GetSystemSharedLayerHandle"),
    cmd!(43, "GetSystemSharedBufferHandle"),
    cmd!(44, "CreateManagedDisplaySeparableLayer"),
    cmd!(45, "SetManagedDisplayLayerSeparationMode"),
    cmd!(46, "SetRecordingLayerCompositionEnabled"),
    cmd!(50, "SetHandlesRequestToDisplay"),
    cmd!(51, "ApproveToDisplay"),
    cmd!(60, "OverrideAutoSleepTimeAndDimmingTime"),
    cmd!(61, "SetMediaPlaybackState"),
    cmd!(62, "SetIdleTimeDetectionExtension"),
    cmd!(63, "GetIdleTimeDetectionExtension"),
    cmd!(64, "SetInputDetectionSourceSet"),
    cmd!(65, "ReportUserIsActive"),
    cmd!(66, "GetCurrentIlluminance"),
    cmd!(67, "IsIlluminanceAvailable"),
    cmd!(68, "SetAutoSleepDisabled"),
    cmd!(69, "IsAutoSleepDisabled"),
    cmd!(70, "ReportMultimediaError"),
    cmd!(71, "GetCurrentIlluminanceEx"),
    cmd!(72, "SetInputDetectionPolicy"),
    cmd!(80, "SetWirelessPriorityMode"),
    cmd!(90, "GetAccumulatedSuspendedTickValue"),
    cmd!(91, "GetAccumulatedSuspendedTickChangedEvent"),
    cmd!(100, "SetAlbumImageTakenNotificationEnabled"),
    cmd!(110, "SetApplicationAlbumUserData"),
    cmd!(120, "SaveCurrentScreenshot"),
    cmd!(130, "SetRecordVolumeMuted"),
    cmd!(230, "Unknown230"),
    cmd!(240, "Unknown240"),
    cmd!(1000, "GetDebugStorageChannel"),
    cmd!(2000, "GetGraphicsSupervisor"),
    cmd!(2400, "SetRtcScreenSharingAudioEnabled"),
];

const AM_WINDOW_CONTROLLER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "CreateWindow"),
    cmd!(1, "GetAppletResourceUserId"),
    cmd!(2, "GetAppletResourceUserIdOfCallerApplet"),
    cmd!(10, "AcquireForegroundRights"),
    cmd!(11, "ReleaseForegroundRights"),
    cmd!(12, "RejectToChangeIntoBackground"),
    cmd!(20, "SetAppletWindowVisibility"),
    cmd!(21, "SetAppletGpuTimeSlice"),
];

const APM_MANAGER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "OpenSession"),
    cmd!(1, "GetPerformanceMode"),
    cmd!(6, "IsCpuOverclockEnabled"),
];

const APM_SESSION_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "SetPerformanceConfiguration"),
    cmd!(1, "GetPerformanceConfiguration"),
    cmd!(2, "SetCpuOverclockEnabled"),
];

const APM_SYS_MANAGER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(1, "GetPerformanceEvent"),
    cmd!(6, "SetCpuBoostMode"),
    cmd!(7, "GetCurrentPerformanceConfiguration"),
];

const APPLET_AE_ALL_SYSTEM_PROXIES_CMDS: &[CommandCatalogEntry] = &[
    cmd!(100, "OpenSystemAppletProxy"),
    cmd!(110, "OpenSystemAppletProxyEx"),
    cmd!(200, "OpenLibraryAppletProxyOld"),
    cmd!(201, "OpenLibraryAppletProxy"),
    cmd!(300, "OpenOverlayAppletProxy"),
    cmd!(350, "OpenSystemApplicationProxy"),
    cmd!(400, "CreateSelfLibraryAppletCreatorForDevelop"),
    cmd!(410, "GetSystemAppletControllerForDebug"),
    cmd!(450, "GetSystemProcessCommonFunctions"),
    cmd!(460, "GetAppletAlternativeFunctions"),
    cmd!(1000, "GetDebugFunctions"),
];

const APPLET_OE_APPLICATION_PROXY_SVC_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "OpenApplicationProxy"),
    cmd!(10, "OpenApplicationProxyWithFlags"),
];

const BPC_MANAGER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "ShutdownSystem"),
    cmd!(1, "RebootSystem"),
    cmd!(2, "GetWakeupReason"),
    cmd!(3, "GetShutdownReason"),
    cmd!(4, "GetAcOk"),
    cmd!(5, "GetBoardPowerControlEvent"),
    cmd!(6, "GetSleepButtonState"),
    cmd!(7, "GetPowerEvent"),
    cmd!(8, "CreateWakeupTimer"),
    cmd!(9, "CancelWakeupTimer"),
    cmd!(10, "EnableWakeupTimerOnDevice"),
    cmd!(11, "CreateWakeupTimerEx"),
    cmd!(12, "GetLastEnabledWakeupTimerType"),
    cmd!(13, "CleanAllWakeupTimers"),
    cmd!(14, "GetPowerButton"),
    cmd!(15, "SetEnableWakeupTimer"),
];

const CLKRST_MANAGER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "OpenSession"),
    cmd!(1, "GetTemperatureThresholds"),
    cmd!(2, "SetTemperature"),
    cmd!(3, "GetModuleStateTable"),
    cmd!(4, "GetModuleStateTableEvent"),
    cmd!(5, "GetModuleStateTableMaxCount"),
];

const CLKRST_SESSION_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "SetClockEnabled"),
    cmd!(1, "SetClockDisabled"),
    cmd!(2, "SetResetAsserted"),
    cmd!(3, "SetResetDeasserted"),
    cmd!(4, "SetPowerEnabled"),
    cmd!(5, "SetPowerDisabled"),
    cmd!(6, "GetState"),
    cmd!(7, "SetClockRate"),
    cmd!(8, "GetClockRate"),
    cmd!(9, "SetMinVClockRate"),
    cmd!(10, "GetPossibleClockRates"),
    cmd!(11, "GetDvfsTable"),
];

const FSP_DIRECTORY_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "Read"), cmd!(1, "GetEntryCount")];

const FSP_FILE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "Read"),
    cmd!(1, "Write"),
    cmd!(2, "Flush"),
    cmd!(3, "SetSize"),
    cmd!(4, "GetSize"),
    cmd!(5, "OperateRange"),
    cmd!(6, "OperateRangeWithBuffer"),
];

const FSP_FILESYSTEM_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "CreateFile"),
    cmd!(1, "DeleteFile"),
    cmd!(2, "CreateDirectory"),
    cmd!(3, "DeleteDirectory"),
    cmd!(4, "DeleteDirectoryRecursively"),
    cmd!(5, "RenameFile"),
    cmd!(6, "RenameDirectory"),
    cmd!(7, "GetEntryType"),
    cmd!(8, "OpenFile"),
    cmd!(9, "OpenDirectory"),
    cmd!(10, "Commit"),
    cmd!(11, "GetFreeSpaceSize"),
    cmd!(12, "GetTotalSpaceSize"),
    cmd!(13, "CleanDirectoryRecursively"),
    cmd!(14, "GetFileTimeStampRaw"),
    cmd!(15, "QueryEntry"),
    cmd!(16, "GetFileSystemAttribute"),
];

const FSP_PROXY_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "OpenFileSystem"),
    cmd!(1, "SetCurrentProcess"),
    cmd!(2, "OpenDataFileSystemByCurrentProcess"),
    cmd!(7, "OpenFileSystemWithPatch"),
    cmd!(8, "OpenFileSystemWithId"),
    cmd!(9, "OpenDataFileSystemByApplicationId"),
    cmd!(11, "OpenBisFileSystem"),
    cmd!(12, "OpenBisStorage"),
    cmd!(13, "InvalidateBisCache"),
    cmd!(17, "OpenHostFileSystem"),
    cmd!(18, "OpenSdCardFileSystem"),
    cmd!(19, "FormatSdCardFileSystem"),
    cmd!(21, "DeleteSaveDataFileSystem"),
    cmd!(22, "CreateSaveDataFileSystem"),
    cmd!(23, "CreateSaveDataFileSystemBySystemSaveDataId"),
    cmd!(24, "RegisterSaveDataFileSystemAtomicDeletion"),
    cmd!(25, "DeleteSaveDataFileSystemBySaveDataSpaceId"),
    cmd!(26, "FormatSdCardDryRun"),
    cmd!(27, "IsExFatSupported"),
    cmd!(28, "DeleteSaveDataFileSystemBySaveDataAttribute"),
    cmd!(30, "OpenGameCardStorage"),
    cmd!(31, "OpenGameCardFileSystem"),
    cmd!(32, "ExtendSaveDataFileSystem"),
    cmd!(33, "DeleteCacheStorage"),
    cmd!(34, "GetCacheStorageSize"),
    cmd!(35, "CreateSaveDataFileSystemByHashSalt"),
    cmd!(36, "OpenHostFileSystemWithOption"),
    cmd!(37, "CreateSaveDataFileSystemWithCreationInfo2"),
    cmd!(51, "OpenSaveDataFileSystem"),
    cmd!(52, "OpenSaveDataFileSystemBySystemSaveDataId"),
    cmd!(53, "OpenReadOnlySaveDataFileSystem"),
    cmd!(57, "ReadSaveDataFileSystemExtraDataBySaveDataSpaceId"),
    cmd!(58, "ReadSaveDataFileSystemExtraData"),
    cmd!(59, "WriteSaveDataFileSystemExtraData"),
    cmd!(60, "OpenSaveDataInfoReader"),
    cmd!(61, "OpenSaveDataInfoReaderBySaveDataSpaceId"),
    cmd!(62, "OpenSaveDataInfoReaderOnlyCacheStorage"),
    cmd!(64, "OpenSaveDataInternalStorageFileSystem"),
    cmd!(65, "UpdateSaveDataMacForDebug"),
    cmd!(66, "WriteSaveDataFileSystemExtraData2"),
    cmd!(67, "FindSaveDataWithFilter"),
    cmd!(68, "OpenSaveDataInfoReaderBySaveDataFilter"),
    cmd!(69, "ReadSaveDataFileSystemExtraDataBySaveDataAttribute"),
    cmd!(
        70,
        "WriteSaveDataFileSystemExtraDataWithMaskBySaveDataAttribute"
    ),
    cmd!(
        71,
        "ReadSaveDataFileSystemExtraDataWithMaskBySaveDataAttribute"
    ),
    cmd!(80, "OpenSaveDataMetaFile"),
    cmd!(81, "OpenSaveDataTransferManager"),
    cmd!(82, "OpenSaveDataTransferManagerVersion2"),
    cmd!(83, "OpenSaveDataTransferProhibiter"),
    cmd!(84, "ListApplicationAccessibleSaveDataOwnerId"),
    cmd!(85, "OpenSaveDataTransferManagerForSaveDataRepair"),
    cmd!(86, "OpenSaveDataMover"),
    cmd!(87, "OpenSaveDataTransferManagerForRepair"),
    cmd!(100, "OpenImageDirectoryFileSystem"),
    cmd!(101, "OpenBaseFileSystem"),
    cmd!(102, "FormatBaseFileSystem"),
    cmd!(110, "OpenContentStorageFileSystem"),
    cmd!(120, "OpenCloudBackupWorkStorageFileSystem"),
    cmd!(130, "OpenCustomStorageFileSystem"),
    cmd!(200, "OpenDataStorageByCurrentProcess"),
    cmd!(201, "OpenDataStorageByProgramId"),
    cmd!(202, "OpenDataStorageByDataId"),
    cmd!(203, "OpenPatchDataStorageByCurrentProcess"),
    cmd!(204, "OpenDataFileSystemByProgramIndex"),
    cmd!(205, "OpenDataStorageWithProgramIndex"),
    cmd!(206, "OpenDataStorageByPath"),
    cmd!(210, "SetCurrentProcess"),
    cmd!(400, "OpenDeviceOperator"),
    cmd!(500, "OpenSdCardDetectionEventNotifier"),
    cmd!(501, "OpenGameCardDetectionEventNotifier"),
    cmd!(510, "OpenSystemDataUpdateEventNotifier"),
    cmd!(511, "NotifySystemDataUpdateEvent"),
    cmd!(520, "SimulateGameCardDetectionEvent"),
    cmd!(600, "SetCurrentPosixTime"),
    cmd!(601, "QuerySaveDataTotalSize"),
    cmd!(602, "VerifySaveDataFileSystem"),
    cmd!(603, "CorruptSaveDataFileSystem"),
    cmd!(604, "CreatePaddingFile"),
    cmd!(605, "DeleteAllPaddingFiles"),
    cmd!(606, "GetRightsId"),
    cmd!(607, "RegisterExternalKey"),
    cmd!(608, "UnregisterAllExternalKey"),
    cmd!(609, "GetRightsIdByPath"),
    cmd!(610, "GetRightsIdAndKeyGenerationByPath"),
    cmd!(611, "SetCurrentPosixTimeWithTimeDifference"),
    cmd!(612, "GetFreeSpaceSizeForSaveData"),
    cmd!(613, "VerifySaveDataFileSystemBySaveDataSpaceId"),
    cmd!(614, "CorruptSaveDataFileSystemBySaveDataSpaceId"),
    cmd!(615, "QuerySaveDataInternalStorageTotalSize"),
    cmd!(616, "GetSaveDataCommitId"),
    cmd!(617, "UnregisterExternalKey"),
    cmd!(620, "SetSdCardEncryptionSeed"),
    cmd!(630, "SetSdCardAccessibility"),
    cmd!(631, "IsSdCardAccessible"),
    cmd!(640, "IsSignedSystemPartitionOnSdCardValid"),
    cmd!(700, "OpenAccessFailureResolver"),
    cmd!(701, "GetAccessFailureDetectionEvent"),
    cmd!(702, "IsAccessFailureDetected"),
    cmd!(710, "ResolveAccessFailure"),
    cmd!(720, "AbandonAccessFailure"),
    cmd!(800, "GetAndClearFileSystemProxyErrorInfo"),
    cmd!(810, "RegisterProgramIndexMapInfo"),
    cmd!(820, "GetContentStorageInfoIndex"),
    cmd!(830, "EncryptStreamPlaySaveData"),
    cmd!(831, "DecryptStreamPlaySaveData"),
    cmd!(1000, "SetBisRootForHost"),
    cmd!(1001, "SetSaveDataSize"),
    cmd!(1002, "SetSaveDataRootPath"),
    cmd!(1003, "DisableAutoSaveDataCreation"),
    cmd!(1004, "SetGlobalAccessLogMode"),
    cmd!(1005, "GetGlobalAccessLogMode"),
    cmd!(1006, "OutputAccessLogToSdCard"),
    cmd!(1007, "RegisterUpdatePartition"),
    cmd!(1008, "OpenRegisteredUpdatePartition"),
    cmd!(1009, "GetAndClearMemoryReportInfo"),
    cmd!(1010, "SetDataStorageRedirectTarget"),
    cmd!(1011, "GetProgramIndexForAccessLog"),
    cmd!(1012, "GetFsStackUsage"),
    cmd!(1013, "UnsetSaveDataRootPath"),
    cmd!(1014, "OutputMultiProgramTagAccessLog"),
    cmd!(1016, "FlushAccessLogOnSdCard"),
    cmd!(1200, "OpenMultiCommitManager"),
];

const HID_APPLET_RESOURCE_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "GetSharedMemoryHandle")];

const HID_SERVER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "CreateAppletResource"),
    cmd!(1, "ActivateDebugPad"),
    cmd!(11, "ActivateTouchScreen"),
    cmd!(21, "ActivateMouse"),
    cmd!(26, "ActivateDebugMouse"),
    cmd!(31, "ActivateKeyboard"),
    cmd!(32, "SendKeyboardLockKeyEvent"),
    cmd!(40, "AcquireXpadIdEventHandle"),
    cmd!(41, "ReleaseXpadIdEventHandle"),
    cmd!(51, "ActivateXpad"),
    cmd!(55, "GetXpadIds"),
    cmd!(56, "ActivateJoyXpad"),
    cmd!(58, "GetJoyXpadLifoHandle"),
    cmd!(59, "GetJoyXpadIds"),
    cmd!(60, "ActivateSixAxisSensor"),
    cmd!(61, "DeactivateSixAxisSensor"),
    cmd!(62, "GetSixAxisSensorLifoHandle"),
    cmd!(63, "ActivateJoySixAxisSensor"),
    cmd!(64, "DeactivateJoySixAxisSensor"),
    cmd!(65, "GetJoySixAxisSensorLifoHandle"),
    cmd!(66, "StartSixAxisSensor"),
    cmd!(67, "StopSixAxisSensor"),
    cmd!(68, "IsSixAxisSensorFusionEnabled"),
    cmd!(69, "EnableSixAxisSensorFusion"),
    cmd!(70, "SetSixAxisSensorFusionParameters"),
    cmd!(71, "GetSixAxisSensorFusionParameters"),
    cmd!(72, "ResetSixAxisSensorFusionParameters"),
    cmd!(73, "SetAccelerometerParameters"),
    cmd!(74, "GetAccelerometerParameters"),
    cmd!(75, "ResetAccelerometerParameters"),
    cmd!(76, "SetAccelerometerPlayMode"),
    cmd!(77, "GetAccelerometerPlayMode"),
    cmd!(78, "ResetAccelerometerPlayMode"),
    cmd!(79, "SetGyroscopeZeroDriftMode"),
    cmd!(80, "GetGyroscopeZeroDriftMode"),
    cmd!(81, "ResetGyroscopeZeroDriftMode"),
    cmd!(82, "IsSixAxisSensorAtRest"),
    cmd!(83, "IsFirmwareUpdateAvailableForSixAxisSensor"),
    cmd!(84, "EnableSixAxisSensorUnalteredPassthrough"),
    cmd!(85, "IsSixAxisSensorUnalteredPassthroughEnabled"),
    cmd!(86, "StoreSixAxisSensorCalibrationParameter"),
    cmd!(87, "LoadSixAxisSensorCalibrationParameter"),
    cmd!(88, "GetSixAxisSensorIcInformation"),
    cmd!(89, "ResetIsSixAxisSensorDeviceNewlyAssigned"),
    cmd!(91, "ActivateGesture"),
    cmd!(92, "SetGestureOutputRanges"),
    cmd!(100, "SetSupportedNpadStyleSet"),
    cmd!(101, "GetSupportedNpadStyleSet"),
    cmd!(102, "SetSupportedNpadIdType"),
    cmd!(103, "ActivateNpad"),
    cmd!(104, "DeactivateNpad"),
    cmd!(106, "AcquireNpadStyleSetUpdateEventHandle"),
    cmd!(107, "DisconnectNpad"),
    cmd!(108, "GetPlayerLedPattern"),
    cmd!(109, "ActivateNpadWithRevision"),
    cmd!(120, "SetNpadJoyHoldType"),
    cmd!(121, "GetNpadJoyHoldType"),
    cmd!(122, "SetNpadJoyAssignmentModeSingleByDefault"),
    cmd!(123, "SetNpadJoyAssignmentModeSingle"),
    cmd!(124, "SetNpadJoyAssignmentModeDual"),
    cmd!(125, "MergeSingleJoyAsDualJoy"),
    cmd!(126, "StartLrAssignmentMode"),
    cmd!(127, "StopLrAssignmentMode"),
    cmd!(128, "SetNpadHandheldActivationMode"),
    cmd!(129, "GetNpadHandheldActivationMode"),
    cmd!(130, "SwapNpadAssignment"),
    cmd!(131, "IsUnintendedHomeButtonInputProtectionEnabled"),
    cmd!(132, "EnableUnintendedHomeButtonInputProtection"),
    cmd!(133, "SetNpadJoyAssignmentModeSingleWithDestination"),
    cmd!(134, "SetNpadAnalogStickUseCenterClamp"),
    cmd!(135, "SetNpadCaptureButtonAssignment"),
    cmd!(136, "ClearNpadCaptureButtonAssignment"),
    cmd!(138, "SetNativeInputValue138"),
    cmd!(200, "GetVibrationDeviceInfo"),
    cmd!(201, "SendVibrationValue"),
    cmd!(202, "GetActualVibrationValue"),
    cmd!(203, "CreateActiveVibrationDeviceList"),
    cmd!(204, "PermitVibration"),
    cmd!(205, "IsVibrationPermitted"),
    cmd!(206, "SendVibrationValues"),
    cmd!(207, "SendVibrationGcErmCommand"),
    cmd!(208, "GetActualVibrationGcErmCommand"),
    cmd!(209, "BeginPermitVibrationSession"),
    cmd!(210, "EndPermitVibrationSession"),
    cmd!(211, "IsVibrationDeviceMounted"),
    cmd!(212, "SendVibrationValueInBool"),
    cmd!(214, "SendNativeVibrationValues"),
    cmd!(300, "ActivateConsoleSixAxisSensor"),
    cmd!(301, "StartConsoleSixAxisSensor"),
    cmd!(302, "StopConsoleSixAxisSensor"),
    cmd!(303, "ActivateSevenSixAxisSensor"),
    cmd!(304, "StartSevenSixAxisSensor"),
    cmd!(305, "StopSevenSixAxisSensor"),
    cmd!(306, "InitializeSevenSixAxisSensor"),
    cmd!(307, "FinalizeSevenSixAxisSensor"),
    cmd!(310, "ResetSevenSixAxisSensorTimestamp"),
    cmd!(400, "IsUsbFullKeyControllerEnabled"),
    cmd!(522, "SetIsPalmaAllConnectable"),
    cmd!(523, "SetIsPalmaPairedConnectable"),
    cmd!(525, "SetPalmaBoostMode"),
    cmd!(527, "EnablePalmaBoostMode"),
    cmd!(1000, "SetNpadCommunicationMode"),
    cmd!(1001, "GetNpadCommunicationMode"),
    cmd!(1002, "SetTouchScreenConfiguration"),
    cmd!(1003, "IsFirmwareUpdateNeededForNotification"),
    cmd!(1004, "SetTouchScreenResolution"),
    cmd!(3110, "RegisterJcmsMemory"),
    cmd!(3136, "SetNmouseButtonConfigJoyLeftJcms"),
    cmd!(3137, "SetNmouseButtonConfigJoyRightJcms"),
    cmd!(3138, "SetMergedNmouseSourceTypes"),
    cmd!(3139, "RegisterNativeInputMemory"),
    cmd!(3150, "SetMouseLibraryVersion"),
];

const NVDRV_SERVICES_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "Open"),
    cmd!(1, "Ioctl"),
    cmd!(2, "Close"),
    cmd!(3, "Initialize"),
    cmd!(4, "QueryEvent"),
    cmd!(5, "MapSharedMem"),
    cmd!(6, "GetStatus"),
    cmd!(7, "SetAruidForTest"),
    cmd!(8, "SetAruid"),
    cmd!(9, "DumpGraphicsMemoryInfo"),
    cmd!(10, "InitializeDevtools"),
    cmd!(11, "Ioctl2"),
    cmd!(12, "Ioctl3"),
    cmd!(13, "SetGraphicsFirmwareMemoryMarginEnabled"),
];

const PCV_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "SetPowerEnabled"),
    cmd!(1, "SetClockEnabled"),
    cmd!(2, "SetClockRate"),
    cmd!(3, "GetClockRate"),
    cmd!(4, "GetState"),
    cmd!(5, "GetPossibleClockRates"),
    cmd!(6, "SetMinVClockRate"),
    cmd!(7, "SetReset"),
    cmd!(8, "SetVoltageEnabled"),
    cmd!(9, "GetVoltageEnabled"),
    cmd!(10, "GetVoltageRange"),
    cmd!(11, "SetVoltageValue"),
    cmd!(12, "GetVoltageValue"),
    cmd!(13, "GetTemperatureThresholds"),
    cmd!(14, "SetTemperature"),
    cmd!(15, "Initialize"),
    cmd!(16, "IsInitialized"),
    cmd!(17, "Finalize"),
    cmd!(18, "PowerOn"),
    cmd!(19, "PowerOff"),
    cmd!(20, "ChangeVoltage"),
    cmd!(21, "GetPowerClockInfoEvent"),
    cmd!(22, "GetOscillatorClock"),
    cmd!(23, "GetDvfsTable"),
    cmd!(24, "GetModuleStateTable"),
    cmd!(25, "GetPowerDomainStateTable"),
    cmd!(26, "GetFuseInfo"),
    cmd!(27, "GetDramId"),
    cmd!(28, "IsPoweredOn"),
    cmd!(29, "GetVoltage"),
];

const PL_SHARED_FONT_MANAGER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "RequestLoad"),
    cmd!(1, "GetLoadState"),
    cmd!(2, "GetSize"),
    cmd!(3, "GetSharedMemoryAddressOffset"),
    cmd!(4, "GetSharedMemoryNativeHandle"),
    cmd!(5, "GetSharedFontInOrderOfPriority"),
    cmd!(6, "GetSharedFontInOrderOfPriorityForSystem"),
    cmd!(100, "RequestApplicationFunctionAuthorization"),
    cmd!(101, "RequestApplicationFunctionAuthorizationByProcessId"),
    cmd!(
        102,
        "RequestApplicationFunctionAuthorizationByApplicationId"
    ),
    cmd!(103, "RefreshApplicationFunctionBlackListDebugRecord"),
    cmd!(104, "RequestApplicationFunctionAuthorizationByProgramId"),
    cmd!(105, "GetFunctionBlackListSystemVersionToAuthorize"),
    cmd!(106, "GetFunctionBlackListVersion"),
    cmd!(1000, "LoadNgWordDataForPlatformRegionChina"),
    cmd!(1001, "GetNgWordDataSizeForPlatformRegionChina"),
    cmd!(2000, "GetBuiltInFontSharedMemory"),
    cmd!(2010, "GetBuiltInFontData"),
];

const SET_SETTINGS_SERVER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetLanguageCode"),
    cmd!(1, "GetAvailableLanguageCodes"),
    cmd!(2, "MakeLanguageCode"),
    cmd!(3, "GetAvailableLanguageCodeCount"),
    cmd!(4, "GetRegionCode"),
    cmd!(5, "GetAvailableLanguageCodes2"),
    cmd!(6, "GetAvailableLanguageCodeCount2"),
    cmd!(7, "GetKeyCodeMap"),
    cmd!(8, "GetQuestFlag"),
    cmd!(9, "GetKeyCodeMap2"),
    cmd!(10, "GetFirmwareVersionForDebug"),
    cmd!(11, "GetDeviceNickName"),
    cmd!(12, "GetKeyCodeMapByPort"),
];

const SET_SYS_SYSTEM_SETTINGS_SERVER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "SetLanguageCode"),
    cmd!(1, "SetNetworkSettings"),
    cmd!(2, "GetNetworkSettings"),
    cmd!(3, "GetFirmwareVersion"),
    cmd!(4, "GetFirmwareVersion2"),
    cmd!(5, "GetFirmwareVersionDigest"),
    cmd!(7, "GetLockScreenFlag"),
    cmd!(8, "SetLockScreenFlag"),
    cmd!(9, "GetBacklightSettings"),
    cmd!(10, "SetBacklightSettings"),
    cmd!(11, "SetBluetoothDevicesSettings"),
    cmd!(12, "GetBluetoothDevicesSettings"),
    cmd!(13, "GetExternalSteadyClockSourceId"),
    cmd!(14, "SetExternalSteadyClockSourceId"),
    cmd!(15, "GetUserSystemClockContext"),
    cmd!(16, "SetUserSystemClockContext"),
    cmd!(17, "GetAccountSettings"),
    cmd!(18, "SetAccountSettings"),
    cmd!(19, "GetAudioVolume"),
    cmd!(20, "SetAudioVolume"),
    cmd!(21, "GetEulaVersions"),
    cmd!(22, "SetEulaVersions"),
    cmd!(23, "GetColorSetId"),
    cmd!(24, "SetColorSetId"),
    cmd!(25, "GetConsoleInformationUploadFlag"),
    cmd!(26, "SetConsoleInformationUploadFlag"),
    cmd!(27, "GetAutomaticApplicationDownloadFlag"),
    cmd!(28, "SetAutomaticApplicationDownloadFlag"),
    cmd!(29, "GetNotificationSettings"),
    cmd!(30, "SetNotificationSettings"),
    cmd!(31, "GetAccountNotificationSettings"),
    cmd!(32, "SetAccountNotificationSettings"),
    cmd!(35, "GetVibrationMasterVolume"),
    cmd!(36, "SetVibrationMasterVolume"),
    cmd!(37, "GetSettingsItemValueSize"),
    cmd!(38, "GetSettingsItemValue"),
    cmd!(39, "GetTvSettings"),
    cmd!(40, "SetTvSettings"),
    cmd!(41, "GetEdid"),
    cmd!(42, "SetEdid"),
    cmd!(43, "GetAudioOutputMode"),
    cmd!(44, "SetAudioOutputMode"),
    cmd!(45, "GetSpeakerAutoMuteFlag"),
    cmd!(46, "SetSpeakerAutoMuteFlag"),
    cmd!(47, "GetQuestFlag"),
    cmd!(48, "SetQuestFlag"),
    cmd!(49, "GetDataDeletionSettings"),
    cmd!(50, "SetDataDeletionSettings"),
    cmd!(51, "GetInitialSystemAppletProgramId"),
    cmd!(52, "GetOverlayDispProgramId"),
    cmd!(53, "GetDeviceTimeZoneLocationName"),
    cmd!(54, "SetDeviceTimeZoneLocationName"),
    cmd!(55, "GetWirelessCertificationFileSize"),
    cmd!(56, "GetWirelessCertificationFile"),
    cmd!(57, "SetRegionCode"),
    cmd!(58, "GetNetworkSystemClockContext"),
    cmd!(59, "SetNetworkSystemClockContext"),
    cmd!(60, "IsUserSystemClockAutomaticCorrectionEnabled"),
    cmd!(61, "SetUserSystemClockAutomaticCorrectionEnabled"),
    cmd!(62, "GetDebugModeFlag"),
    cmd!(63, "GetPrimaryAlbumStorage"),
    cmd!(64, "SetPrimaryAlbumStorage"),
    cmd!(65, "GetUsb30EnableFlag"),
    cmd!(66, "SetUsb30EnableFlag"),
    cmd!(67, "GetBatteryLot"),
    cmd!(68, "GetSerialNumber"),
    cmd!(69, "GetNfcEnableFlag"),
    cmd!(70, "SetNfcEnableFlag"),
    cmd!(71, "GetSleepSettings"),
    cmd!(72, "SetSleepSettings"),
    cmd!(73, "GetWirelessLanEnableFlag"),
    cmd!(74, "SetWirelessLanEnableFlag"),
    cmd!(75, "GetInitialLaunchSettings"),
    cmd!(76, "SetInitialLaunchSettings"),
    cmd!(77, "GetDeviceNickName"),
    cmd!(78, "SetDeviceNickName"),
    cmd!(79, "GetProductModel"),
    cmd!(88, "GetBluetoothEnableFlag"),
    cmd!(89, "SetBluetoothEnableFlag"),
    cmd!(90, "GetMiiAuthorId"),
    cmd!(95, "GetAutoUpdateEnableFlag"),
    cmd!(96, "SetAutoUpdateEnableFlag"),
    cmd!(99, "GetBatteryPercentageFlag"),
    cmd!(100, "SetBatteryPercentageFlag"),
    cmd!(105, "SetExternalSteadyClockInternalOffset"),
    cmd!(106, "GetExternalSteadyClockInternalOffset"),
    cmd!(120, "GetPushNotificationActivityModeOnSleep"),
    cmd!(121, "SetPushNotificationActivityModeOnSleep"),
    cmd!(124, "GetErrorReportSharePermission"),
    cmd!(125, "SetErrorReportSharePermission"),
    cmd!(126, "GetAppletLaunchFlags"),
    cmd!(127, "SetAppletLaunchFlags"),
    cmd!(136, "GetKeyboardLayout"),
    cmd!(137, "SetKeyboardLayout"),
    cmd!(149, "GetRebootlessSystemUpdateVersion"),
    cmd!(183, "GetPlatformRegion"),
    cmd!(187, "GetTouchScreenMode"),
];

const SM_USER_INTERFACE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "Initialize"),
    cmd!(1, "GetService"),
    cmd!(2, "RegisterService"),
    cmd!(3, "UnregisterService"),
    cmd!(4, "DetachClient"),
    cmd!(65000, "AtmosphereInstallMitm"),
    cmd!(65001, "AtmosphereUninstallMitm"),
    cmd!(65002, "Deprecated_AtmosphereAssociatePidTidForMitm"),
    cmd!(65003, "AtmosphereAcknowledgeMitmSession"),
    cmd!(65004, "AtmosphereHasMitm"),
    cmd!(65005, "AtmosphereWaitMitm"),
    cmd!(65006, "AtmosphereDeclareFutureMitm"),
    cmd!(65100, "AtmosphereHasService"),
    cmd!(65101, "AtmosphereWaitService"),
];

const SPSM_POWER_STATE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetState"),
    cmd!(1, "EnterSleep"),
    cmd!(2, "GetLastWakeReason"),
    cmd!(3, "Shutdown"),
    cmd!(4, "GetNotificationMessageEventHandle"),
    cmd!(5, "ReceiveNotificationMessage"),
    cmd!(6, "AnalyzeLogForLastSleepWakeSequence"),
    cmd!(7, "ResetEventLog"),
    cmd!(8, "AnalyzePerformanceLogForLastSleepWakeSequence"),
    cmd!(9, "ChangeHomeButtonLongPressingTime"),
    cmd!(10, "PutErrorState"),
    cmd!(11, "InvalidateCurrentHomeButtonPressing"),
];

const TIME_STATIC_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetStandardUserSystemClock"),
    cmd!(1, "GetStandardNetworkSystemClock"),
    cmd!(2, "GetStandardSteadyClock"),
    cmd!(3, "GetTimeZoneService"),
    cmd!(4, "GetStandardLocalSystemClock"),
    cmd!(5, "GetEphemeralNetworkSystemClock"),
    cmd!(20, "GetSharedMemoryNativeHandle"),
    cmd!(50, "SetStandardSteadyClockInternalOffset"),
    cmd!(51, "GetStandardSteadyClockRtcValue"),
    cmd!(100, "IsStandardUserSystemClockAutomaticCorrectionEnabled"),
    cmd!(101, "SetStandardUserSystemClockAutomaticCorrectionEnabled"),
    cmd!(102, "GetStandardUserSystemClockInitialYear"),
    cmd!(200, "IsStandardNetworkSystemClockAccuracySufficient"),
    cmd!(
        201,
        "GetStandardUserSystemClockAutomaticCorrectionUpdatedTime"
    ),
    cmd!(300, "CalculateMonotonicSystemClockBaseTimePoint"),
    cmd!(400, "GetClockSnapshot"),
    cmd!(401, "GetClockSnapshotFromSystemClockContext"),
    cmd!(500, "CalculateStandardUserSystemClockDifferenceByUser"),
    cmd!(501, "CalculateSpanBetween"),
];

const TIME_STEADY_CLOCK_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetCurrentTimePoint"),
    cmd!(2, "GetTestOffset"),
    cmd!(3, "SetTestOffset"),
    cmd!(100, "GetRtcValue"),
    cmd!(101, "IsRtcResetDetected"),
    cmd!(102, "GetSetupResultValue"),
    cmd!(200, "GetInternalOffset"),
];

const TIME_SYSTEM_CLOCK_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetCurrentTime"),
    cmd!(1, "SetCurrentTime"),
    cmd!(2, "GetSystemClockContext"),
    cmd!(3, "SetSystemClockContext"),
    cmd!(4, "GetOperationEventReadableHandle"),
];

const TIME_ZONE_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetDeviceLocationName"),
    cmd!(1, "SetDeviceLocationName"),
    cmd!(2, "GetTotalLocationNameCount"),
    cmd!(3, "LoadLocationNameList"),
    cmd!(4, "LoadTimeZoneRule"),
    cmd!(5, "GetTimeZoneRuleVersion"),
    cmd!(6, "GetDeviceLocationNameAndUpdatedTime"),
    cmd!(7, "SetDeviceLocationNameWithTimeZoneRule"),
    cmd!(8, "ParseTimeZoneBinary"),
    cmd!(20, "GetDeviceLocationNameOperationEventReadableHandle"),
    cmd!(100, "ToCalendarTime"),
    cmd!(101, "ToCalendarTimeWithMyRule"),
    cmd!(201, "ToPosixTime"),
    cmd!(202, "ToPosixTimeWithMyRule"),
];

const VI_APPLICATION_DISPLAY_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(100, "GetRelayService"),
    cmd!(101, "GetSystemDisplayService"),
    cmd!(102, "GetManagerDisplayService"),
    cmd!(103, "GetIndirectDisplayTransactionService"),
    cmd!(1000, "ListDisplays"),
    cmd!(1010, "OpenDisplay"),
    cmd!(1011, "OpenDefaultDisplay"),
    cmd!(1020, "CloseDisplay"),
    cmd!(1101, "SetDisplayEnabled"),
    cmd!(1102, "GetDisplayResolution"),
    cmd!(2020, "OpenLayer"),
    cmd!(2021, "CloseLayer"),
    cmd!(2030, "CreateStrayLayer"),
    cmd!(2031, "DestroyStrayLayer"),
    cmd!(2101, "SetLayerScalingMode"),
    cmd!(2102, "ConvertScalingMode"),
    cmd!(2103, "Cmd2103"),
    cmd!(2450, "GetIndirectLayerImageMap"),
    cmd!(2451, "GetIndirectLayerImageCropMap"),
    cmd!(2460, "GetIndirectLayerImageRequiredMemoryInfo"),
    cmd!(5202, "GetDisplayVsyncEvent"),
    cmd!(5203, "GetDisplayVsyncEventForDebug"),
];

const VI_APPLICATION_ROOT_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetDisplayService"),
    cmd!(1, "GetDisplayServiceWithProxyNameExchange"),
];

const VI_MANAGER_ROOT_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(2, "GetDisplayService"),
    cmd!(3, "GetDisplayServiceWithProxyNameExchange"),
    cmd!(100, "PrepareFatal"),
    cmd!(101, "ShowFatal"),
    cmd!(102, "DrawFatalRectangle"),
    cmd!(103, "DrawFatalText32"),
];

const VI_SYSTEM_ROOT_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(1, "GetDisplayService"),
    cmd!(3, "GetDisplayServiceWithProxyNameExchange"),
];

const ECTX_CONTEXT_REGISTRAR_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "Complete")];

const ECTX_AW_CMDS: &[CommandCatalogEntry] =
    &[cmd!(0, "CreateContextRegistrar"), cmd!(1, "CommitContext")];

const ECTX_W_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "CreateContextRegistrar"),
    cmd!(1, "CommitContext"),
    cmd!(2, "RemoveContext"),
];

const ECTX_R_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetContextInfo"),
    cmd!(1, "PullContext"),
    cmd!(2, "ListContextDescriptorWithResultForDebug"),
];

const ERPT_C_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "SubmitContext"),
    cmd!(1, "CreateReportV0"),
    cmd!(5, "UpdateAwakeTime"),
    cmd!(11, "CreateReportV1"),
    cmd!(12, "CreateReport"),
];

const ERPT_R_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "OpenReport"),
    cmd!(1, "OpenManager"),
    cmd!(2, "OpenAttachment"),
];

const PREPO_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(10100, "SaveReportOld"),
    cmd!(10101, "SaveReportWithUserOld"),
    cmd!(10102, "SaveReportOld2"),
    cmd!(10103, "SaveReportWithUserOld2"),
    cmd!(10104, "SaveReportOld3"),
    cmd!(10105, "SaveReportWithUserOld3"),
    cmd!(10106, "SaveReport"),
    cmd!(10107, "SaveReportWithUser"),
    cmd!(10200, "RequestImmediateTransmission"),
    cmd!(10300, "GetTransmissionStatus"),
    cmd!(10400, "GetSystemSessionId"),
    cmd!(20100, "SaveSystemReportOld"),
    cmd!(20101, "SaveSystemReportWithUserOld"),
    cmd!(20102, "SaveSystemReport"),
    cmd!(20103, "SaveSystemReportWithUser"),
];

const BCAT_CREATOR_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "CreateBcatService"),
    cmd!(1, "CreateDeliveryCacheStorageService"),
    cmd!(2, "CreateDeliveryCacheStorageServiceWithApplicationId"),
    cmd!(3, "CreateDeliveryCacheProgressService"),
    cmd!(4, "CreateDeliveryCacheProgressServiceWithApplicationId"),
];

const BCAT_DIRECTORY_SERVICE_CMDS: &[CommandCatalogEntry] =
    &[cmd!(0, "Open"), cmd!(1, "Read"), cmd!(2, "GetCount")];

const BCAT_FILE_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "Open"),
    cmd!(1, "Read"),
    cmd!(2, "GetSize"),
    cmd!(3, "GetDigest"),
];

const BCAT_PROGRESS_SERVICE_CMDS: &[CommandCatalogEntry] =
    &[cmd!(0, "GetEvent"), cmd!(1, "GetImpl")];

const BT_USER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "LeClientReadCharacteristic"),
    cmd!(1, "LeClientReadDescriptor"),
    cmd!(2, "LeClientWriteCharacteristic"),
    cmd!(3, "LeClientWriteDescriptor"),
    cmd!(4, "LeClientRegisterNotification"),
    cmd!(5, "LeClientDeregisterNotification"),
    cmd!(6, "SetLeResponse"),
    cmd!(7, "LeSendIndication"),
    cmd!(8, "GetLeEventInfo"),
    cmd!(9, "RegisterBleEvent"),
];

const BTM_USER_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "GetCore")];

const BTM_USER_CORE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "AcquireBleScanEvent"),
    cmd!(1, "GetBleScanFilterParameter"),
    cmd!(2, "GetBleScanFilterParameter2"),
    cmd!(3, "StartBleScanForGeneral"),
    cmd!(4, "StopBleScanForGeneral"),
    cmd!(5, "GetBleScanResultsForGeneral"),
    cmd!(6, "StartBleScanForPaired"),
    cmd!(7, "StopBleScanForPaired"),
    cmd!(8, "StartBleScanForSmartDevice"),
    cmd!(9, "StopBleScanForSmartDevice"),
    cmd!(10, "GetBleScanResultsForSmartDevice"),
    cmd!(17, "AcquireBleConnectionEvent"),
    cmd!(18, "BleConnect"),
    cmd!(19, "BleDisconnect"),
    cmd!(20, "BleGetConnectionState"),
    cmd!(21, "AcquireBlePairingEvent"),
    cmd!(22, "BlePairDevice"),
    cmd!(23, "BleUnPairDevice"),
    cmd!(24, "BleUnPairDevice2"),
    cmd!(25, "BleGetPairedDevices"),
    cmd!(26, "AcquireBleServiceDiscoveryEvent"),
    cmd!(27, "GetGattServices"),
    cmd!(28, "GetGattService"),
    cmd!(29, "GetGattIncludedServices"),
    cmd!(30, "GetBelongingGattService"),
    cmd!(31, "GetGattCharacteristics"),
    cmd!(32, "GetGattDescriptors"),
    cmd!(33, "AcquireBleMtuConfigEvent"),
    cmd!(34, "ConfigureBleMtu"),
    cmd!(35, "GetBleMtu"),
    cmd!(36, "RegisterBleGattDataPath"),
    cmd!(37, "UnregisterBleGattDataPath"),
];

const BCAT_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(10100, "RequestSyncDeliveryCache"),
    cmd!(10101, "RequestSyncDeliveryCacheWithDirectoryName"),
    cmd!(30100, "SetPassphrase"),
    cmd!(30300, "RegisterSystemApplicationDeliveryTasks"),
    cmd!(90201, "ClearDeliveryCacheStorage"),
];

const BCAT_STORAGE_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "CreateFileService"),
    cmd!(1, "CreateDirectoryService"),
    cmd!(10, "EnumerateDeliveryCacheDirectory"),
];

const CAPS_A_CMDS: &[CommandCatalogEntry] = &[
    cmd!(1, "GetAlbumFileList"),
    cmd!(3, "DeleteAlbumFile"),
    cmd!(5, "IsAlbumMounted"),
    cmd!(18, "Unknown18"),
    cmd!(101, "GetAlbumFileListEx0"),
    cmd!(401, "GetAutoSavingStorage"),
    cmd!(50011, "GetAlbumAccessResultForDebug"),
];

const CAPS_C_CMDS: &[CommandCatalogEntry] = &[cmd!(33, "SetShimLibraryVersion")];

const CAPS_DC_CMDS: &[CommandCatalogEntry] = &[
    cmd!(3001, "DecodeJpeg"),
    cmd!(4001, "ShrinkJpeg"),
    cmd!(4002, "ShrinkJpegEx"),
];

const CAPS_SC_CMDS: &[CommandCatalogEntry] = &[
    cmd!(1, "CaptureRawImage"),
    cmd!(1001, "RequestTakingScreenShot"),
    cmd!(1009, "CancelTakingScreenShot"),
];

const CAPS_SS_CMDS: &[CommandCatalogEntry] = &[
    cmd!(203, "SaveScreenShotEx0"),
    cmd!(206, "SaveEditedScreenShotEx1"),
];

const CAPS_SU_CMDS: &[CommandCatalogEntry] = &[
    cmd!(32, "SetShimLibraryVersion"),
    cmd!(203, "SaveScreenShotEx0"),
    cmd!(205, "SaveScreenShotEx1"),
];

const CAPS_U_CMDS: &[CommandCatalogEntry] = &[
    cmd!(32, "SetShimLibraryVersion"),
    cmd!(102, "GetAlbumFileList0AafeAruidDeprecated"),
    cmd!(142, "GetAlbumFileList3AaeAruid"),
];

const FATAL_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "ThrowFatal"),
    cmd!(1, "ThrowFatalWithPolicy"),
    cmd!(2, "ThrowFatalWithCpuContext"),
];

const FATAL_PRIVATE_CMDS: &[CommandCatalogEntry] =
    &[cmd!(0, "GetFatalEvent"), cmd!(10, "GetFatalContext")];

const HWOPUS_DECODER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "DecodeInterleavedOld"),
    cmd!(1, "SetContext"),
    cmd!(2, "DecodeInterleavedForMultiStreamOld"),
    cmd!(3, "SetContextForMultiStream"),
    cmd!(4, "DecodeInterleavedWithPerfOld"),
    cmd!(5, "DecodeInterleavedForMultiStreamWithPerfOld"),
    cmd!(6, "DecodeInterleavedWithPerfAndResetOld"),
    cmd!(7, "DecodeInterleavedForMultiStreamWithPerfAndResetOld"),
    cmd!(8, "DecodeInterleaved"),
    cmd!(9, "DecodeInterleavedForMultiStream"),
];

const HWOPUS_MANAGER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "OpenHardwareOpusDecoder"),
    cmd!(1, "GetWorkBufferSize"),
    cmd!(2, "OpenHardwareOpusDecoderForMultiStream"),
    cmd!(3, "GetWorkBufferSizeForMultiStream"),
    cmd!(4, "OpenHardwareOpusDecoderEx"),
    cmd!(5, "GetWorkBufferSizeEx"),
    cmd!(6, "OpenHardwareOpusDecoderForMultiStreamEx"),
    cmd!(7, "GetWorkBufferSizeForMultiStreamEx"),
    cmd!(8, "GetWorkBufferSizeExEx"),
    cmd!(9, "GetWorkBufferSizeForMultiStreamExEx"),
];

const LDN_CLIENT_PROCESS_MONITOR_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "RegisterClient")];

const LDN_MONITOR_CREATOR_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "CreateMonitorService")];

const LDN_MONITOR_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetStateForMonitor"),
    cmd!(100, "InitializeMonitor"),
    cmd!(101, "FinalizeMonitor"),
];

const LDN_SYSTEM_CREATOR_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "CreateSystemLocalCommunicationService"),
    cmd!(1, "CreateClientProcessMonitor"),
];

const LDN_SYSTEM_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetState"),
    cmd!(100, "AttachStateChangeEvent"),
    cmd!(400, "InitializeSystem"),
    cmd!(401, "FinalizeSystem"),
    cmd!(403, "InitializeSystem2"),
];

const LDN_USER_CREATOR_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "CreateUserLocalCommunicationService"),
    cmd!(1, "CreateClientProcessMonitor"),
];

const LDN_USER_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetState"),
    cmd!(1, "GetNetworkInfo"),
    cmd!(2, "GetIpv4Address"),
    cmd!(3, "GetDisconnectReason"),
    cmd!(4, "GetSecurityParameter"),
    cmd!(5, "GetNetworkConfig"),
    cmd!(100, "AttachStateChangeEvent"),
    cmd!(101, "GetNetworkInfoLatestUpdate"),
    cmd!(102, "Scan"),
    cmd!(103, "ScanPrivate"),
    cmd!(104, "SetWirelessControllerRestriction"),
    cmd!(106, "SetProtocol"),
    cmd!(200, "OpenAccessPoint"),
    cmd!(201, "CloseAccessPoint"),
    cmd!(202, "CreateNetwork"),
    cmd!(203, "CreateNetworkPrivate"),
    cmd!(204, "DestroyNetwork"),
    cmd!(206, "SetAdvertiseData"),
    cmd!(207, "SetStationAcceptPolicy"),
    cmd!(208, "AddAcceptFilterEntry"),
    cmd!(300, "OpenStation"),
    cmd!(301, "CloseStation"),
    cmd!(302, "Connect"),
    cmd!(304, "Disconnect"),
    cmd!(400, "Initialize"),
    cmd!(401, "Finalize"),
    cmd!(402, "Initialize2"),
];

const MII_DATABASE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "IsUpdated"),
    cmd!(1, "IsFullDatabase"),
    cmd!(2, "GetCount"),
    cmd!(3, "Get"),
    cmd!(4, "Get1"),
    cmd!(5, "UpdateLatest"),
    cmd!(6, "BuildRandom"),
    cmd!(7, "BuildDefault"),
    cmd!(8, "Get2"),
    cmd!(9, "Get3"),
    cmd!(10, "UpdateLatest1"),
    cmd!(11, "FindIndex"),
    cmd!(12, "Move"),
    cmd!(13, "AddOrReplace"),
    cmd!(14, "Delete"),
    cmd!(15, "DestroyFile"),
    cmd!(16, "DeleteFile"),
    cmd!(17, "Format"),
    cmd!(18, "Import"),
    cmd!(19, "Export"),
    cmd!(20, "IsBrokenDatabaseWithClearFlag"),
    cmd!(21, "GetIndex"),
    cmd!(22, "SetInterfaceVersion"),
    cmd!(23, "Convert"),
    cmd!(24, "ConvertCoreDataToCharInfo"),
    cmd!(25, "ConvertCharInfoToCoreData"),
    cmd!(26, "Append"),
];

const MII_IMAGE_DATABASE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "Initialize"),
    cmd!(10, "Reload"),
    cmd!(11, "GetCount"),
    cmd!(12, "IsEmpty"),
    cmd!(13, "IsFull"),
    cmd!(14, "GetAttribute"),
    cmd!(15, "LoadImage"),
    cmd!(16, "AddOrUpdateImage"),
    cmd!(17, "DeleteImages"),
    cmd!(100, "DeleteFile"),
    cmd!(101, "DestroyFile"),
    cmd!(102, "ImportFile"),
    cmd!(103, "ExportFile"),
    cmd!(104, "ForceInitialize"),
];

const MII_STATIC_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "GetDatabaseService")];

const IRS_CMDS: &[CommandCatalogEntry] = &[
    cmd!(302, "ActivateIrsensor"),
    cmd!(303, "DeactivateIrsensor"),
    cmd!(304, "GetIrsensorSharedMemoryHandle"),
    cmd!(305, "StopImageProcessor"),
    cmd!(306, "RunMomentProcessor"),
    cmd!(307, "RunClusteringProcessor"),
    cmd!(308, "RunImageTransferProcessor"),
    cmd!(309, "GetImageTransferProcessorState"),
    cmd!(310, "RunTeraPluginProcessor"),
    cmd!(311, "GetNpadIrCameraHandle"),
    cmd!(312, "RunPointingProcessor"),
    cmd!(313, "SuspendImageProcessor"),
    cmd!(314, "CheckFirmwareVersion"),
    cmd!(315, "SetFunctionLevel"),
    cmd!(316, "RunImageTransferExProcessor"),
    cmd!(317, "RunIrLedProcessor"),
    cmd!(318, "StopImageProcessorAsync"),
    cmd!(319, "ActivateIrsensorWithFunctionLevel"),
];

const MM_USER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "InitializeOld"),
    cmd!(1, "FinalizeOld"),
    cmd!(2, "SetAndWaitOld"),
    cmd!(3, "GetOld"),
    cmd!(4, "Initialize"),
    cmd!(5, "Finalize"),
    cmd!(6, "SetAndWait"),
    cmd!(7, "Get"),
];

const NFC_AM_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "Initialize"),
    cmd!(1, "Finalize"),
    cmd!(2, "NotifyForegroundApplet"),
];

const NFC_AM_MANAGER_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "CreateAmNfcInterface")];

const NFC_SYSTEM_INTERFACE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "InitializeOld"),
    cmd!(1, "FinalizeOld"),
    cmd!(2, "GetStateOld"),
    cmd!(3, "IsNfcEnabledOld"),
    cmd!(100, "SetNfcEnabledOld"),
    cmd!(400, "Initialize"),
    cmd!(401, "Finalize"),
    cmd!(402, "GetState"),
    cmd!(403, "IsNfcEnabled"),
    cmd!(404, "ListDevices"),
    cmd!(405, "GetDeviceState"),
    cmd!(406, "GetNpadId"),
    cmd!(407, "AttachAvailabilityChangeEvent"),
    cmd!(408, "StartDetection"),
    cmd!(409, "StopDetection"),
    cmd!(410, "GetTagInfo"),
    cmd!(411, "AttachActivateEvent"),
    cmd!(412, "AttachDeactivateEvent"),
    cmd!(500, "SetNfcEnabled"),
];

const NFC_SYSTEM_MANAGER_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "CreateSystemNfcInterface")];

const NFC_USER_INTERFACE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "InitializeOld"),
    cmd!(1, "FinalizeOld"),
    cmd!(2, "GetStateOld"),
    cmd!(3, "IsNfcEnabledOld"),
    cmd!(400, "Initialize"),
    cmd!(401, "Finalize"),
    cmd!(402, "GetState"),
    cmd!(403, "IsNfcEnabled"),
    cmd!(404, "ListDevices"),
    cmd!(405, "GetDeviceState"),
    cmd!(406, "GetNpadId"),
    cmd!(407, "AttachAvailabilityChangeEvent"),
    cmd!(408, "StartDetection"),
    cmd!(409, "StopDetection"),
    cmd!(410, "GetTagInfo"),
    cmd!(411, "AttachActivateEvent"),
    cmd!(412, "AttachDeactivateEvent"),
];

const NFC_USER_MANAGER_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "CreateUserNfcInterface")];

const NFP_DEBUG_MANAGER_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "CreateDebugInterface")];

const NFP_INTERFACE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "Initialize"),
    cmd!(1, "Finalize"),
    cmd!(2, "ListDevices"),
    cmd!(3, "StartDetection"),
    cmd!(4, "StopDetection"),
    cmd!(5, "Mount"),
    cmd!(6, "Unmount"),
    cmd!(7, "OpenApplicationArea"),
    cmd!(8, "GetApplicationArea"),
    cmd!(9, "SetApplicationArea"),
    cmd!(10, "Flush"),
    cmd!(11, "Restore"),
    cmd!(12, "CreateApplicationArea"),
    cmd!(13, "GetTagInfo"),
    cmd!(14, "GetRegisterInfo"),
    cmd!(15, "GetCommonInfo"),
    cmd!(16, "GetModelInfo"),
    cmd!(17, "AttachActivateEvent"),
    cmd!(18, "AttachDeactivateEvent"),
    cmd!(19, "GetState"),
    cmd!(20, "GetDeviceState"),
    cmd!(21, "GetNpadId"),
    cmd!(22, "GetApplicationAreaSize"),
    cmd!(23, "AttachAvailabilityChangeEvent"),
    cmd!(24, "RecreateApplicationArea"),
    cmd!(25, "StartDetectionWithFilter"),
    cmd!(300, "InitializeEx"),
];

const NFP_SYSTEM_MANAGER_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "CreateSystemInterface")];

const NFP_USER_MANAGER_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "CreateUserInterface")];

const NGC_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetContentVersion"),
    cmd!(1, "CheckProfanityWords"),
    cmd!(2, "MaskProfanityWordsInText"),
    cmd!(3, "Reload"),
    cmd!(4, "CheckProfanityWords2"),
    cmd!(5, "MaskProfanityWordsInText2"),
];

const NGCT_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "Match"), cmd!(1, "Filter")];

const OLSC_DAEMON_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetApplicationAutoTransferSetting"),
    cmd!(1, "SetApplicationAutoTransferSetting"),
    cmd!(2, "GetGlobalAutoUploadSetting"),
    cmd!(5, "GetGlobalAutoDownloadSetting"),
];

const OLSC_REMOTE_STORAGE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(14, "GetDataNewnessByApplicationId"),
    cmd!(22, "GetSecondarySave"),
];

const OLSC_S_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetTransferTaskListController"),
    cmd!(1, "GetRemoteStorageController"),
    cmd!(2, "GetDaemonController"),
    cmd!(105, "GetTransferTaskErrorInfo"),
    cmd!(200, "GetDataTransferPolicy"),
    cmd!(10000, "GetOlscServiceForSystemService"),
];

const OLSC_TRANSFER_TASK_LIST_CMDS: &[CommandCatalogEntry] = &[cmd!(16, "GetTransferTaskCount")];

const OLSC_U_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "Initialize"),
    cmd!(13, "GetSaveDataBackupSetting"),
    cmd!(14, "SetSaveDataBackupSettingEnabled"),
];

const PSM_MANU_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "EnableVdd50StateControl"),
    cmd!(1, "DisableVdd50StateControl"),
    cmd!(2, "SetVdd50State"),
];

const PSM_SERVER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetBatteryChargePercentage"),
    cmd!(1, "GetChargerType"),
    cmd!(2, "EnableBatteryCharging"),
    cmd!(3, "DisableBatteryCharging"),
    cmd!(4, "IsBatteryChargingEnabled"),
    cmd!(5, "AcquireControllerPowerSupply"),
    cmd!(6, "ReleaseControllerPowerSupply"),
    cmd!(7, "OpenSession"),
    cmd!(8, "EnableEnoughPowerChargeEmulation"),
    cmd!(9, "DisableEnoughPowerChargeEmulation"),
    cmd!(10, "EnableFastBatteryCharging"),
    cmd!(11, "DisableFastBatteryCharging"),
    cmd!(12, "GetBatteryVoltageState"),
    cmd!(13, "GetRawBatteryChargePercentage"),
    cmd!(14, "IsEnoughPowerSupplied"),
    cmd!(15, "GetBatteryAgePercentage"),
    cmd!(16, "GetBatteryChargeInfoEvent"),
    cmd!(17, "GetBatteryChargeInfoFields"),
    cmd!(18, "GetBatteryChargeCalibratedEvent"),
];

const PSM_SESSION_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "BindStateChangeEvent"),
    cmd!(1, "UnbindStateChangeEvent"),
    cmd!(2, "SetChargerTypeChangeEventEnabled"),
    cmd!(3, "SetPowerSupplyChangeEventEnabled"),
    cmd!(4, "SetBatteryVoltageStateChangeEventEnabled"),
];

const RO_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "LoadModule"),
    cmd!(1, "UnloadModule"),
    cmd!(2, "LoadNrr"),
    cmd!(3, "UnloadNrr"),
    cmd!(4, "Initialize"),
    cmd!(10, "LoadNrrEx"),
];

const RO_DMNT_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "GetProcessModuleInfo")];

const SPL_CRYPTO_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetConfig"),
    cmd!(1, "ModularExponentiate"),
    cmd!(2, "GenerateAesKek"),
    cmd!(3, "LoadAesKey"),
    cmd!(4, "GenerateAesKey"),
    cmd!(5, "SetConfig"),
    cmd!(7, "GenerateRandomBytes"),
    cmd!(11, "IsDevelopment"),
    cmd!(13, "DecryptDeviceUniqueData"),
    cmd!(14, "DecryptAesKey"),
    cmd!(15, "CryptAesCtr"),
    cmd!(16, "ComputeCmac"),
    cmd!(21, "AllocateAesKeyslot"),
    cmd!(22, "DeallocateAesKeySlot"),
    cmd!(23, "GetAesKeyslotAvailableEvent"),
    cmd!(24, "SetBootReason"),
    cmd!(25, "GetBootReason"),
    cmd!(30, "ReencryptDeviceUniqueData"),
];

const SPL_ES_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetConfig"),
    cmd!(1, "ModularExponentiate"),
    cmd!(2, "GenerateAesKek"),
    cmd!(3, "LoadAesKey"),
    cmd!(4, "GenerateAesKey"),
    cmd!(5, "SetConfig"),
    cmd!(7, "GenerateRandomBytes"),
    cmd!(11, "IsDevelopment"),
    cmd!(17, "ImportEsKey"),
    cmd!(18, "UnwrapTitleKey"),
    cmd!(20, "PrepareEsCommonKey"),
    cmd!(24, "SetBootReason"),
    cmd!(25, "GetBootReason"),
    cmd!(28, "DecryptAndStoreDrmDeviceCertKey"),
    cmd!(29, "ModularExponentiateWithDrmDeviceCertKey"),
    cmd!(31, "PrepareEsArchiveKey"),
    cmd!(32, "LoadPreparedAesKey"),
];

const SPL_FS_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetConfig"),
    cmd!(1, "ModularExponentiate"),
    cmd!(2, "GenerateAesKek"),
    cmd!(3, "LoadAesKey"),
    cmd!(4, "GenerateAesKey"),
    cmd!(5, "SetConfig"),
    cmd!(7, "GenerateRandomBytes"),
    cmd!(9, "ImportLotusKey"),
    cmd!(10, "DecryptLotusMessage"),
    cmd!(11, "IsDevelopment"),
    cmd!(12, "GenerateSpecificAesKey"),
    cmd!(14, "DecryptAesKey"),
    cmd!(15, "CryptAesCtr"),
    cmd!(16, "ComputeCmac"),
    cmd!(19, "LoadTitleKey"),
    cmd!(21, "AllocateAesKeyslot"),
    cmd!(22, "DeallocateAesKeySlot"),
    cmd!(23, "GetAesKeyslotAvailableEvent"),
    cmd!(24, "SetBootReason"),
    cmd!(25, "GetBootReason"),
    cmd!(31, "GetPackage2Hash"),
];

const SPL_GENERAL_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetConfig"),
    cmd!(1, "ModularExponentiate"),
    cmd!(5, "SetConfig"),
    cmd!(7, "GenerateRandomBytes"),
    cmd!(11, "IsDevelopment"),
    cmd!(24, "SetBootReason"),
    cmd!(25, "GetBootReason"),
];

const FSP_SAVE_DATA_INFO_READER_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "ReadSaveDataInfo")];

const FSP_MULTI_COMMIT_MANAGER_CMDS: &[CommandCatalogEntry] = &[cmd!(1, "Add"), cmd!(2, "Commit")];

const FSP_STORAGE_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "Read"), cmd!(4, "GetSize")];

const ACC_U0_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetUserCount"),
    cmd!(1, "GetUserExistence"),
    cmd!(2, "ListAllUsers"),
    cmd!(3, "ListOpenUsers"),
    cmd!(4, "GetLastOpenedUser"),
    cmd!(5, "GetProfile"),
    cmd!(50, "IsUserRegistrationRequestPermitted"),
    cmd!(51, "TrySelectUserWithoutInteractionDeprecated"),
    cmd!(52, "TrySelectUserWithoutInteraction"),
    cmd!(60, "ListOpenContextStoredUsers"),
    cmd!(100, "InitializeApplicationInfo"),
    cmd!(101, "GetBaasAccountManagerForApplication"),
    cmd!(110, "StoreSaveDataThumbnail"),
    cmd!(131, "ListOpenContextStoredUsers"),
    cmd!(140, "InitializeApplicationInfoRestricted"),
    cmd!(141, "ListQualifiedUsers"),
    cmd!(150, "IsUserAccountSwitchLocked"),
    cmd!(160, "InitializeApplicationInfoV2"),
];

const ACC_U1_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetUserCount"),
    cmd!(1, "GetUserExistence"),
    cmd!(2, "ListAllUsers"),
    cmd!(3, "ListOpenUsers"),
    cmd!(4, "GetLastOpenedUser"),
    cmd!(5, "GetProfile"),
    cmd!(50, "IsUserRegistrationRequestPermitted"),
    cmd!(51, "TrySelectUserWithoutInteractionDeprecated"),
    cmd!(52, "TrySelectUserWithoutInteraction"),
    cmd!(60, "ListOpenContextStoredUsers"),
    cmd!(102, "GetBaasAccountManagerForSystemService"),
    cmd!(110, "StoreSaveDataThumbnail"),
    cmd!(140, "ListQualifiedUsers"),
];

const ACC_PROFILE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "Get"),
    cmd!(1, "GetBase"),
    cmd!(10, "GetImageSize"),
    cmd!(11, "LoadImage"),
];

const ACC_MANAGER_FOR_APPLICATION_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "CheckAvailability"),
    cmd!(1, "GetAccountId"),
    cmd!(2, "EnsureIdTokenCacheAsync"),
    cmd!(3, "LoadIdTokenCacheDeprecated"),
    cmd!(4, "LoadIdTokenCache"),
    cmd!(130, "GetNintendoAccountUserResourceCacheForApplication"),
    cmd!(136, "GetNintendoAccountUserResourceCache"),
    cmd!(160, "StoreOpenContext"),
];

const ACC_MANAGER_FOR_SYSTEM_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "CheckAvailability"),
    cmd!(1, "GetAccountId"),
    cmd!(3, "LoadIdTokenCacheDeprecated"),
    cmd!(4, "LoadIdTokenCache"),
    cmd!(143, "GetNetworkServiceLicenseCacheEx"),
];

const AOC_PURCHASE_EVENT_MANAGER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "SetDefaultDeliveryTarget"),
    cmd!(1, "SetDeliveryTarget"),
    cmd!(2, "GetPurchasedEvent"),
    cmd!(3, "PopPurchasedProductInfo"),
    cmd!(4, "PopPurchasedProductInfoWithUid"),
];

const NVMEMP_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "Open"), cmd!(1, "GetAruid")];

const AM_LIBRARY_APPLET_ACCESSOR_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetAppletStateChangedEvent"),
    cmd!(1, "IsCompleted"),
    cmd!(10, "Start"),
    cmd!(20, "RequestExit"),
    cmd!(25, "Terminate"),
    cmd!(30, "GetResult"),
    cmd!(50, "SetOutOfFocusApplicationSuspendingEnabled"),
    cmd!(60, "PresetLibraryAppletGpuTimeSliceZero"),
    cmd!(90, "Unknown90"),
    cmd!(100, "PushInData"),
    cmd!(101, "PopOutData"),
    cmd!(103, "PushInteractiveInData"),
    cmd!(104, "PopInteractiveOutData"),
    cmd!(105, "GetPopOutDataEvent"),
    cmd!(106, "GetPopInteractiveOutDataEvent"),
    cmd!(110, "NeedsToExitProcess"),
    cmd!(120, "GetLibraryAppletInfo"),
    cmd!(150, "RequestForAppletToGetForeground"),
    cmd!(160, "GetIndirectLayerConsumerHandle"),
    cmd!(170, "Unknown170"),
];

const AM_TRANSFER_STORAGE_ACCESSOR_CMDS: &[CommandCatalogEntry] =
    &[cmd!(0, "GetSize"), cmd!(1, "GetHandle")];

const HID_ACTIVE_VIBRATION_DEVICE_LIST_CMDS: &[CommandCatalogEntry] =
    &[cmd!(0, "ActivateVibrationDevice")];

const AUDOUT_MANAGER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "ListAudioOuts"),
    cmd!(1, "OpenAudioOut"),
    cmd!(2, "ListAudioOutsAuto"),
    cmd!(3, "OpenAudioOutAuto"),
];

const AUDOUT_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetAudioOutState"),
    cmd!(1, "Start"),
    cmd!(2, "Stop"),
    cmd!(3, "AppendAudioOutBuffer"),
    cmd!(4, "RegisterBufferEvent"),
    cmd!(5, "GetReleasedAudioOutBuffers"),
    cmd!(6, "ContainsAudioOutBuffer"),
    cmd!(7, "AppendAudioOutBufferAuto"),
    cmd!(8, "GetReleasedAudioOutBuffersAuto"),
    cmd!(9, "GetAudioOutBufferCount"),
    cmd!(10, "GetAudioOutPlayedSampleCount"),
    cmd!(11, "FlushAudioOutBuffers"),
    cmd!(12, "SetAudioOutVolume"),
    cmd!(13, "GetAudioOutVolume"),
];

const AUDREN_MANAGER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "OpenAudioRenderer"),
    cmd!(1, "GetWorkBufferSize"),
    cmd!(2, "GetAudioDeviceService"),
    cmd!(3, "OpenAudioRendererForManualExecution"),
    cmd!(4, "GetAudioDeviceServiceWithRevisionInfo"),
];

const AUDREN_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetSampleRate"),
    cmd!(1, "GetSampleCount"),
    cmd!(2, "GetMixBufferCount"),
    cmd!(3, "GetState"),
    cmd!(4, "RequestUpdate"),
    cmd!(5, "Start"),
    cmd!(6, "Stop"),
    cmd!(7, "QuerySystemEvent"),
    cmd!(8, "SetRenderingTimeLimit"),
    cmd!(9, "GetRenderingTimeLimit"),
    cmd!(10, "RequestUpdateAuto"),
    cmd!(11, "ExecuteAudioRendererRendering"),
    cmd!(12, "SetVoiceDropParameter"),
    cmd!(13, "GetVoiceDropParameter"),
];

const AUDIO_DEVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "ListAudioDeviceName"),
    cmd!(1, "SetAudioDeviceOutputVolume"),
    cmd!(2, "GetAudioDeviceOutputVolume"),
    cmd!(3, "GetActiveAudioDeviceName"),
    cmd!(4, "QueryAudioDeviceSystemEvent"),
    cmd!(5, "GetActiveChannelCount"),
    cmd!(6, "ListAudioDeviceNameAuto"),
    cmd!(7, "SetAudioDeviceOutputVolumeAuto"),
    cmd!(8, "GetAudioDeviceOutputVolumeAuto"),
    cmd!(10, "GetActiveAudioDeviceNameAuto"),
    cmd!(11, "QueryAudioDeviceInputEvent"),
    cmd!(12, "QueryAudioDeviceOutputEvent"),
    cmd!(13, "GetActiveAudioOutputDeviceName"),
    cmd!(14, "ListAudioOutputDeviceName"),
    cmd!(17, "AcquireAudioOutputDeviceNotification"),
    cmd!(18, "ReleaseAudioOutputDeviceNotification"),
    cmd!(19, "SetAudioDeviceOutputVolumeAutoTuneEnabled"),
    cmd!(20, "IsAudioDeviceOutputVolumeAutoTuneEnabled"),
];

const AUDCTL_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetTargetVolume"),
    cmd!(1, "SetTargetVolume"),
    cmd!(2, "GetTargetVolumeMin"),
    cmd!(3, "GetTargetVolumeMax"),
    cmd!(4, "IsTargetMute"),
    cmd!(5, "SetTargetMute"),
    cmd!(9, "GetAudioOutputMode"),
    cmd!(10, "SetAudioOutputMode"),
    cmd!(12, "GetForceMutePolicy"),
    cmd!(13, "GetOutputModeSetting"),
    cmd!(14, "SetOutputModeSetting"),
    cmd!(17, "SetHeadphoneOutputLevelMode"),
    cmd!(18, "GetHeadphoneOutputLevelMode"),
    cmd!(22, "NotifyHeadphoneVolumeWarningDisplayedEvent"),
    cmd!(30, "SetSpeakerAutoMuteEnabled"),
    cmd!(31, "IsSpeakerAutoMuteEnabled"),
    cmd!(32, "GetActiveOutputTarget"),
    cmd!(34, "AcquireTargetNotification"),
];

const AUDIN_MANAGER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "ListAudioIns"),
    cmd!(1, "OpenAudioIn"),
    cmd!(2, "ListAudioInsAuto"),
    cmd!(3, "OpenAudioInAuto"),
    cmd!(4, "ListAudioInsAutoFiltered"),
    cmd!(5, "OpenAudioInProtocolSpecified"),
];

const AUDIN_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetAudioInState"),
    cmd!(1, "Start"),
    cmd!(2, "Stop"),
    cmd!(3, "AppendAudioInBuffer"),
    cmd!(4, "RegisterBufferEvent"),
    cmd!(5, "GetReleasedAudioInBuffers"),
    cmd!(6, "ContainsAudioInBuffer"),
    cmd!(7, "AppendUacInBuffer"),
    cmd!(8, "AppendAudioInBufferAuto"),
    cmd!(9, "GetReleasedAudioInBuffersAuto"),
    cmd!(10, "AppendUacInBufferAuto"),
    cmd!(11, "GetAudioInBufferCount"),
    cmd!(12, "SetDeviceGain"),
    cmd!(13, "GetDeviceGain"),
    cmd!(14, "FlushAudioInBuffers"),
];

const VI_SYSTEM_DISPLAY_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(2204, "GetLayerZ"),
    cmd!(2205, "SetLayerZ"),
    cmd!(2207, "SetLayerVisibility"),
    cmd!(3000, "ListDisplayModes"),
    cmd!(3200, "GetDisplayMode"),
];

const VI_MANAGER_DISPLAY_SERVICE_CMDS: &[CommandCatalogEntry] = &[
    cmd!(2010, "CreateManagedLayer"),
    cmd!(2011, "DestroyManagedLayer"),
    cmd!(6000, "AddToLayerStack"),
    cmd!(6002, "SetLayerVisibility"),
];

const NVNFLINGER_HOS_BINDER_DRIVER_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "TransactParcel"),
    cmd!(1, "AdjustRefcount"),
    cmd!(2, "GetNativeHandle"),
    cmd!(3, "TransactParcelAuto"),
];

const NIFM_STATIC_CMDS: &[CommandCatalogEntry] = &[
    cmd!(4, "CreateGeneralServiceOld"),
    cmd!(5, "CreateGeneralService"),
];

const NIFM_GENERAL_CMDS: &[CommandCatalogEntry] = &[
    cmd!(1, "GetClientId"),
    cmd!(4, "CreateRequest"),
    cmd!(12, "GetCurrentIpAddress"),
    cmd!(15, "GetCurrentIpConfigInfo"),
    cmd!(16, "SetWirelessCommunicationEnabled"),
    cmd!(17, "IsWirelessCommunicationEnabled"),
    cmd!(18, "GetInternetConnectionStatus"),
    cmd!(19, "SetEthernetCommunicationEnabled"),
    cmd!(20, "IsEthernetCommunicationEnabled"),
    cmd!(21, "IsAnyInternetRequestAccepted"),
    cmd!(22, "IsAnyForegroundRequestAccepted"),
    cmd!(33, "ConfirmSystemAvailability"),
    cmd!(34, "SetBackgroundRequestEnabled"),
];

const NIFM_REQUEST_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "GetRequestState"),
    cmd!(1, "GetResult"),
    cmd!(2, "GetSystemEventReadableHandles"),
    cmd!(3, "Cancel"),
    cmd!(4, "Submit"),
    cmd!(6, "SetRequirementPreset"),
    cmd!(11, "SetConnectionConfirmationOption"),
];

const NIM_ECA_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "CreateServerInterface"),
    cmd!(4, "IsLargeResourceAvailable"),
    cmd!(5, "CreateServerInterface2"),
];

const NIM_SHOP_SERVER_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "CreateAccessorInterface")];

const NIM_SHOP_ACCESSOR_CMDS: &[CommandCatalogEntry] = &[cmd!(0, "CreateAsyncInterface")];

const NIM_SHOP_ASYNC_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "Cancel"),
    cmd!(1, "GetSize"),
    cmd!(2, "Read"),
    cmd!(3, "GetErrorCode"),
    cmd!(4, "Request"),
    cmd!(5, "Prepare"),
];

const NTC_STATIC_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "OpenEnsureNetworkClockAvailabilityService"),
    cmd!(100, "SuspendAutonomicTimeCorrection"),
    cmd!(101, "ResumeAutonomicTimeCorrection"),
];

const NTC_ENSURE_CLOCK_CMDS: &[CommandCatalogEntry] = &[
    cmd!(0, "StartTask"),
    cmd!(1, "GetFinishNotificationEvent"),
    cmd!(2, "GetResult"),
    cmd!(3, "Cancel"),
    cmd!(4, "IsProcessing"),
    cmd!(5, "GetServerTime"),
];

/// Named HOS services strictly sorted by [`ServiceCatalogEntry::name`].
pub const SERVICES: &[ServiceCatalogEntry] = &[
    ServiceCatalogEntry {
        name: "aoc:u",
        root_interface: "aoc::IAddOnContentManager",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "apm",
        root_interface: "apm::IManager",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "apm:sys",
        root_interface: "apm:sys::ISystemManager",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "appletAE",
        root_interface: "appletAE::IAllSystemAppletProxiesService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "appletOE",
        root_interface: "appletOE::IApplicationProxyService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "audin:u",
        root_interface: "audin:u::IAudioInManager",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "bcat:a",
        root_interface: "nn::bcat::detail::ipc::IServiceCreator",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "bcat:m",
        root_interface: "nn::bcat::detail::ipc::IServiceCreator",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "bcat:s",
        root_interface: "nn::bcat::detail::ipc::IServiceCreator",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "bcat:u",
        root_interface: "nn::bcat::detail::ipc::IServiceCreator",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "bpc",
        root_interface: "bpc::IBoardPowerControlManager",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "bt",
        root_interface: "nn::bluetooth::IBluetoothUser",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "btm:u",
        root_interface: "nn::btm::IBtmUser",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "caps:a",
        root_interface: "nn::capsrv::sf::IAlbumAccessorService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "caps:c",
        root_interface: "nn::capsrv::sf::IAlbumControlService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "caps:dc",
        root_interface: "nn::capsrv::sf::IDecoderControlService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "caps:sc",
        root_interface: "nn::capsrv::sf::IScreenShotControlService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "caps:ss",
        root_interface: "nn::capsrv::sf::IScreenShotService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "caps:su",
        root_interface: "nn::capsrv::sf::IScreenShotApplicationService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "caps:u",
        root_interface: "nn::capsrv::sf::IAlbumApplicationService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "clkrst",
        root_interface: "clkrst::IClkrstManager",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "csrng",
        root_interface: "spl::IRandomInterface",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "dispdrv",
        root_interface: "nvnflinger::IHOSBinderDriver",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "ectx:aw",
        root_interface: "ectx:aw::IApplicationWriter",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "ectx:r",
        root_interface: "ectx:r::IContextReader",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "ectx:w",
        root_interface: "ectx:w::IContextWriter",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "erpt:c",
        root_interface: "erpt::IContext",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "erpt:r",
        root_interface: "erpt::ISession",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "fatal:p",
        root_interface: "fatal::IPrivateService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "fatal:u",
        root_interface: "fatal::IService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "fsp-srv",
        root_interface: "fsp-srv::IFileSystemProxy",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "hid",
        root_interface: "hid::IHidServer",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "hwopus",
        root_interface: "nn::codec::detail::IHardwareOpusDecoderManager",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "irs",
        root_interface: "irs::IIrSensorServer",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "ldn:m",
        root_interface: "nn::ldn::detail::IMonitorServiceCreator",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "ldn:s",
        root_interface: "nn::ldn::detail::ISystemServiceCreator",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "ldn:u",
        root_interface: "nn::ldn::detail::IUserServiceCreator",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "ldr:ro",
        root_interface: "ro::IRoInterface",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "mii:e",
        root_interface: "nn::mii::detail::IStaticService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "mii:u",
        root_interface: "nn::mii::detail::IStaticService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "miiimg",
        root_interface: "nn::mii::detail::IImageDatabaseService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "mm:u",
        root_interface: "mm:u",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "nfc:am",
        root_interface: "nfc:am",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "nfc:sys",
        root_interface: "nfc:sys",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "nfc:user",
        root_interface: "nfc:user",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "nfp:dbg",
        root_interface: "nfp::IDebugManager",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "nfp:sys",
        root_interface: "nfp::ISystemManager",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "nfp:user",
        root_interface: "nfp::IUserManager",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "ngc:u",
        root_interface: "ngc::IProfanityFilter",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "ngct:u",
        root_interface: "ngct::IService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "nifm:a",
        root_interface: "nifm::IStaticService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "nim:eca",
        root_interface: "nn::nim::detail::IShopServiceAccessServerInterface",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "ntc",
        root_interface: "nn::ntc::detail::service::IStaticService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "nvdrv",
        root_interface: "nvdrv::INvDrvServices",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "nvdrv:a",
        root_interface: "nvdrv::INvDrvServices",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "nvdrv:s",
        root_interface: "nvdrv::INvDrvServices",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "nvdrv:t",
        root_interface: "nvdrv::INvDrvServices",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "nvmemp",
        root_interface: "nvdrv::NVMEMP",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "olsc:s",
        root_interface: "nn::olsc::srv::IOlscServiceForSystemService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "olsc:u",
        root_interface: "nn::olsc::srv::IOlscServiceForApplication",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "pcv",
        root_interface: "pcv::IPcvService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "pl:u",
        root_interface: "pl::ISharedFontManager",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "prepo:a",
        root_interface: "prepo::IPlayReportService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "prepo:a2",
        root_interface: "prepo::IPlayReportService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "prepo:m",
        root_interface: "prepo::IPlayReportService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "prepo:s",
        root_interface: "prepo::IPlayReportService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "prepo:u",
        root_interface: "prepo::IPlayReportService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "psm",
        root_interface: "psm::IPsmServer",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "psm:manu",
        root_interface: "psm:manu::IPsmServer",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "ro:1",
        root_interface: "ro::IRoInterface",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "ro:dmnt",
        root_interface: "ro:dmnt::IDebugMonitorInterface",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "set",
        root_interface: "set::ISettingsServer",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "set:sys",
        root_interface: "set:sys::ISystemSettingsServer",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "sm:",
        root_interface: "sm::IUserInterface",
        tipc_interface: Some("sm::IUserInterface::tipc"),
    },
    ServiceCatalogEntry {
        name: "spl:",
        root_interface: "spl::IGeneralInterface",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "spl:es",
        root_interface: "spl::IEsInterface",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "spl:fs",
        root_interface: "spl::IFsInterface",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "spl:manu",
        root_interface: "spl::ICryptoInterface",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "spl:mig",
        root_interface: "spl::ICryptoInterface",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "spl:ssl",
        root_interface: "spl::ICryptoInterface",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "spsm",
        root_interface: "spsm::IPowerStateInterface",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "time:a",
        root_interface: "time::IStaticService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "time:r",
        root_interface: "time::IStaticService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "time:s",
        root_interface: "time::IStaticService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "time:su",
        root_interface: "time::IStaticService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "time:u",
        root_interface: "time::IStaticService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "vi:m",
        root_interface: "vi::IManagerRootService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "vi:s",
        root_interface: "vi::ISystemRootService",
        tipc_interface: None,
    },
    ServiceCatalogEntry {
        name: "vi:u",
        root_interface: "vi::IApplicationRootService",
        tipc_interface: None,
    },
];

/// HOS interfaces strictly sorted by [`InterfaceCatalogEntry::interface`].
pub const INTERFACES: &[InterfaceCatalogEntry] = &[
    InterfaceCatalogEntry {
        interface: "NFC::IAm",
        commands: NFC_AM_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "NFC::ISystem",
        commands: NFC_SYSTEM_INTERFACE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "NFC::IUser",
        commands: NFC_USER_INTERFACE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "NFP:IDebug",
        commands: NFP_INTERFACE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "NFP:ISystem",
        commands: NFP_INTERFACE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "NFP:IUser",
        commands: NFP_INTERFACE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "acc::IAccountServiceForApplication",
        commands: ACC_U0_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "acc::IAccountServiceForSystemService",
        commands: ACC_U1_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "acc::IManagerForApplication",
        commands: ACC_MANAGER_FOR_APPLICATION_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "acc::IManagerForSystemService",
        commands: ACC_MANAGER_FOR_SYSTEM_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "acc::IProfile",
        commands: ACC_PROFILE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "am::IApplicationFunctions",
        commands: AM_APPLICATION_FUNCTIONS_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "am::IApplicationProxy",
        commands: AM_APPLICATION_PROXY_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "am::IAudioController",
        commands: AM_AUDIO_CONTROLLER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "am::ICommonStateGetter",
        commands: AM_COMMON_STATE_GETTER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "am::IDebugFunctions",
        commands: AM_DEBUG_FUNCTIONS_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "am::IDisplayController",
        commands: AM_DISPLAY_CONTROLLER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "am::ILibraryAppletAccessor",
        commands: AM_LIBRARY_APPLET_ACCESSOR_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "am::ILibraryAppletCreator",
        commands: AM_LIBRARY_APPLET_CREATOR_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "am::ILockAccessor",
        commands: AM_LOCK_ACCESSOR_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "am::ISelfController",
        commands: AM_SELF_CONTROLLER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "am::IStorage",
        commands: AM_STORAGE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "am::IStorageAccessor",
        commands: AM_STORAGE_ACCESSOR_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "am::ITransferStorageAccessor",
        commands: AM_TRANSFER_STORAGE_ACCESSOR_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "am::IWindowController",
        commands: AM_WINDOW_CONTROLLER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "aoc::IAddOnContentManager",
        commands: AOC_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "aoc::IPurchaseEventManager",
        commands: AOC_PURCHASE_EVENT_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "apm::IManager",
        commands: APM_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "apm::ISession",
        commands: APM_SESSION_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "apm:sys::ISystemManager",
        commands: APM_SYS_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "appletAE::IAllSystemAppletProxiesService",
        commands: APPLET_AE_ALL_SYSTEM_PROXIES_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "appletOE::IApplicationProxyService",
        commands: APPLET_OE_APPLICATION_PROXY_SVC_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "audctl::IAudioController",
        commands: AUDCTL_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "audin:u::IAudioIn",
        commands: AUDIN_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "audin:u::IAudioInManager",
        commands: AUDIN_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "audout:u::IAudioOut",
        commands: AUDOUT_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "audout:u::IAudioOutManager",
        commands: AUDOUT_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "audren:u::IAudioDevice",
        commands: AUDIO_DEVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "audren:u::IAudioRenderer",
        commands: AUDREN_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "audren:u::IAudioRendererManager",
        commands: AUDREN_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "bpc::IBoardPowerControlManager",
        commands: BPC_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "clkrst::IClkrstManager",
        commands: CLKRST_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "clkrst::IClkrstSession",
        commands: CLKRST_SESSION_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "ectx:aw::IApplicationWriter",
        commands: ECTX_AW_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "ectx:r::IContextReader",
        commands: ECTX_R_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "ectx:w::IContextWriter",
        commands: ECTX_W_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "erpt::IContext",
        commands: ERPT_C_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "erpt::ISession",
        commands: ERPT_R_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "fatal::IPrivateService",
        commands: FATAL_PRIVATE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "fatal::IService",
        commands: FATAL_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "fsp-srv::IDirectory",
        commands: FSP_DIRECTORY_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "fsp-srv::IFile",
        commands: FSP_FILE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "fsp-srv::IFileSystem",
        commands: FSP_FILESYSTEM_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "fsp-srv::IFileSystemProxy",
        commands: FSP_PROXY_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "fsp-srv::IMultiCommitManager",
        commands: FSP_MULTI_COMMIT_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "fsp-srv::ISaveDataInfoReader",
        commands: FSP_SAVE_DATA_INFO_READER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "fsp-srv::IStorage",
        commands: FSP_STORAGE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "hid::IActiveVibrationDeviceList",
        commands: HID_ACTIVE_VIBRATION_DEVICE_LIST_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "hid::IAppletResource",
        commands: HID_APPLET_RESOURCE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "hid::IHidServer",
        commands: HID_SERVER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "irs::IIrSensorServer",
        commands: IRS_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "mm:u",
        commands: MM_USER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nfc:am",
        commands: NFC_AM_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nfc:sys",
        commands: NFC_SYSTEM_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nfc:user",
        commands: NFC_USER_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nfp::IDebugManager",
        commands: NFP_DEBUG_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nfp::ISystemManager",
        commands: NFP_SYSTEM_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nfp::IUserManager",
        commands: NFP_USER_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "ngc::IProfanityFilter",
        commands: NGC_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "ngct::IService",
        commands: NGCT_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nifm::IGeneralService",
        commands: NIFM_GENERAL_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nifm::IRequest",
        commands: NIFM_REQUEST_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nifm::IStaticService",
        commands: NIFM_STATIC_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::bcat::detail::ipc::IBcatService",
        commands: BCAT_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::bcat::detail::ipc::IDeliveryCacheDirectoryService",
        commands: BCAT_DIRECTORY_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::bcat::detail::ipc::IDeliveryCacheFileService",
        commands: BCAT_FILE_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::bcat::detail::ipc::IDeliveryCacheProgressService",
        commands: BCAT_PROGRESS_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::bcat::detail::ipc::IDeliveryCacheStorageService",
        commands: BCAT_STORAGE_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::bcat::detail::ipc::IServiceCreator",
        commands: BCAT_CREATOR_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::bluetooth::IBluetoothUser",
        commands: BT_USER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::btm::IBtmUser",
        commands: BTM_USER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::btm::IBtmUserCore",
        commands: BTM_USER_CORE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::capsrv::sf::IAlbumAccessorService",
        commands: CAPS_A_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::capsrv::sf::IAlbumApplicationService",
        commands: CAPS_U_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::capsrv::sf::IAlbumControlService",
        commands: CAPS_C_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::capsrv::sf::IDecoderControlService",
        commands: CAPS_DC_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::capsrv::sf::IScreenShotApplicationService",
        commands: CAPS_SU_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::capsrv::sf::IScreenShotControlService",
        commands: CAPS_SC_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::capsrv::sf::IScreenShotService",
        commands: CAPS_SS_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::codec::detail::IHardwareOpusDecoder",
        commands: HWOPUS_DECODER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::codec::detail::IHardwareOpusDecoderManager",
        commands: HWOPUS_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::err::context::IContextRegistrar",
        commands: ECTX_CONTEXT_REGISTRAR_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::ldn::detail::IClientProcessMonitor",
        commands: LDN_CLIENT_PROCESS_MONITOR_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::ldn::detail::IMonitorService",
        commands: LDN_MONITOR_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::ldn::detail::IMonitorServiceCreator",
        commands: LDN_MONITOR_CREATOR_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::ldn::detail::ISystemLocalCommunicationService",
        commands: LDN_SYSTEM_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::ldn::detail::ISystemServiceCreator",
        commands: LDN_SYSTEM_CREATOR_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::ldn::detail::IUserLocalCommunicationService",
        commands: LDN_USER_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::ldn::detail::IUserServiceCreator",
        commands: LDN_USER_CREATOR_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::mii::detail::IDatabaseService",
        commands: MII_DATABASE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::mii::detail::IImageDatabaseService",
        commands: MII_IMAGE_DATABASE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::mii::detail::IStaticService",
        commands: MII_STATIC_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::nim::detail::IShopServiceAccessServer",
        commands: NIM_SHOP_SERVER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::nim::detail::IShopServiceAccessServerInterface",
        commands: NIM_ECA_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::nim::detail::IShopServiceAccessor",
        commands: NIM_SHOP_ACCESSOR_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::nim::detail::IShopServiceAsync",
        commands: NIM_SHOP_ASYNC_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::ntc::detail::service::IEnsureNetworkClockAvailabilityService",
        commands: NTC_ENSURE_CLOCK_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::ntc::detail::service::IStaticService",
        commands: NTC_STATIC_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::olsc::srv::IDaemonController",
        commands: OLSC_DAEMON_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::olsc::srv::IOlscServiceForApplication",
        commands: OLSC_U_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::olsc::srv::IOlscServiceForSystemService",
        commands: OLSC_S_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::olsc::srv::IRemoteStorageController",
        commands: OLSC_REMOTE_STORAGE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nn::olsc::srv::ITransferTaskListController",
        commands: OLSC_TRANSFER_TASK_LIST_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nvdrv::INvDrvServices",
        commands: NVDRV_SERVICES_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nvdrv::NVMEMP",
        commands: NVMEMP_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "nvnflinger::IHOSBinderDriver",
        commands: NVNFLINGER_HOS_BINDER_DRIVER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "pcv::IPcvService",
        commands: PCV_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "pl::ISharedFontManager",
        commands: PL_SHARED_FONT_MANAGER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "prepo::IPlayReportService",
        commands: PREPO_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "psm::IPsmServer",
        commands: PSM_SERVER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "psm::IPsmSession",
        commands: PSM_SESSION_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "psm:manu::IPsmServer",
        commands: PSM_MANU_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "ro::IRoInterface",
        commands: RO_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "ro:dmnt::IDebugMonitorInterface",
        commands: RO_DMNT_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "set::ISettingsServer",
        commands: SET_SETTINGS_SERVER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "set:sys::ISystemSettingsServer",
        commands: SET_SYS_SYSTEM_SETTINGS_SERVER_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "sm::IUserInterface",
        commands: SM_USER_INTERFACE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "sm::IUserInterface::tipc",
        commands: SM_USER_INTERFACE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "spl::ICryptoInterface",
        commands: SPL_CRYPTO_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "spl::IEsInterface",
        commands: SPL_ES_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "spl::IFsInterface",
        commands: SPL_FS_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "spl::IGeneralInterface",
        commands: SPL_GENERAL_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "spl::IRandomInterface",
        commands: SPL_RANDOM_INTERFACE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "spsm::IPowerStateInterface",
        commands: SPSM_POWER_STATE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "time::IStaticService",
        commands: TIME_STATIC_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "time::ISteadyClock",
        commands: TIME_STEADY_CLOCK_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "time::ISystemClock",
        commands: TIME_SYSTEM_CLOCK_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "time::ITimeZoneService",
        commands: TIME_ZONE_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "vi::IApplicationDisplayService",
        commands: VI_APPLICATION_DISPLAY_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "vi::IApplicationRootService",
        commands: VI_APPLICATION_ROOT_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "vi::IManagerDisplayService",
        commands: VI_MANAGER_DISPLAY_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "vi::IManagerRootService",
        commands: VI_MANAGER_ROOT_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "vi::ISystemDisplayService",
        commands: VI_SYSTEM_DISPLAY_SERVICE_CMDS,
    },
    InterfaceCatalogEntry {
        interface: "vi::ISystemRootService",
        commands: VI_SYSTEM_ROOT_SERVICE_CMDS,
    },
];

/// Looks up a named HOS service in [`SERVICES`] using `O(log N)` binary search.
#[must_use]
pub fn lookup_service(name: &str) -> Option<&'static ServiceCatalogEntry> {
    SERVICES
        .binary_search_by_key(&name, |entry| entry.name)
        .ok()
        .and_then(|idx| SERVICES.get(idx))
}

/// Looks up a command name by canonical interface name and `cmd_id` in [`INTERFACES`].
#[must_use]
pub fn lookup_command(interface: &str, cmd_id: u32) -> Option<&'static str> {
    let iface = INTERFACES
        .binary_search_by_key(&interface, |entry| entry.interface)
        .ok()
        .and_then(|idx| INTERFACES.get(idx))?;
    iface
        .commands
        .binary_search_by_key(&cmd_id, |cmd| cmd.cmd_id)
        .ok()
        .and_then(|idx| iface.commands.get(idx))
        .map(|cmd| cmd.name)
}

/// Looks up a root service command name by service name and `cmd_id`.
#[must_use]
pub fn lookup_service_command(service: &str, cmd_id: u32) -> Option<&'static str> {
    lookup_service(service).and_then(|entry| lookup_command(entry.root_interface, cmd_id))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn services_table_is_strictly_sorted_and_resolves_interfaces() {
        assert_ne!(SERVICES, []);
        for pair in SERVICES.windows(2) {
            if let [prev, next] = pair {
                assert!(
                    prev.name < next.name,
                    "SERVICES out of order or duplicate: {:?} >= {:?}",
                    prev.name,
                    next.name
                );
            }
        }
        for entry in SERVICES {
            assert_ne!(entry.name, "");
            assert_ne!(entry.root_interface, "");
            assert!(
                INTERFACES
                    .binary_search_by_key(&entry.root_interface, |i| i.interface)
                    .is_ok(),
                "missing root_interface {} for service {}",
                entry.root_interface,
                entry.name
            );
            if let Some(tipc) = entry.tipc_interface {
                assert_ne!(tipc, "");
                assert!(
                    INTERFACES
                        .binary_search_by_key(&tipc, |i| i.interface)
                        .is_ok(),
                    "missing tipc_interface {} for service {}",
                    tipc,
                    entry.name
                );
            }
        }
    }

    #[test]
    fn interfaces_and_commands_are_strictly_sorted_without_duplicates() {
        assert_ne!(INTERFACES, []);
        for pair in INTERFACES.windows(2) {
            if let [prev, next] = pair {
                assert!(
                    prev.interface < next.interface,
                    "INTERFACES out of order or duplicate: {:?} >= {:?}",
                    prev.interface,
                    next.interface
                );
            }
        }
        for iface in INTERFACES {
            assert_ne!(iface.interface, "");
            assert!(
                !iface.commands.is_empty(),
                "interface {} has empty command table",
                iface.interface
            );
            for pair in iface.commands.windows(2) {
                if let [prev, next] = pair {
                    assert!(
                        prev.cmd_id < next.cmd_id,
                        "commands in {} out of order or duplicate: {} >= {}",
                        iface.interface,
                        prev.cmd_id,
                        next.cmd_id
                    );
                }
            }
            for entry in iface.commands {
                assert!(
                    !entry.name.is_empty(),
                    "empty command name in {} cmd {}",
                    iface.interface,
                    entry.cmd_id
                );
            }
        }
    }

    #[test]
    fn lookup_service_hits_and_misses() {
        let sm = lookup_service("sm:");
        assert_eq!(
            sm,
            Some(&ServiceCatalogEntry {
                name: "sm:",
                root_interface: "sm::IUserInterface",
                tipc_interface: Some("sm::IUserInterface::tipc"),
            })
        );
        assert_eq!(
            lookup_service("fsp-srv").map(|e| e.root_interface),
            Some("fsp-srv::IFileSystemProxy")
        );
        assert_eq!(
            lookup_service("time:u").map(|e| e.root_interface),
            Some("time::IStaticService")
        );
        assert_eq!(
            lookup_service("time:s").map(|e| e.root_interface),
            Some("time::IStaticService")
        );
        assert_eq!(
            lookup_service("time:a").map(|e| e.root_interface),
            Some("time::IStaticService")
        );
        assert_eq!(
            lookup_service("nvdrv:a").map(|e| e.root_interface),
            Some("nvdrv::INvDrvServices")
        );
        assert_eq!(
            lookup_service("pl:u").map(|e| e.root_interface),
            Some("pl::ISharedFontManager")
        );
        assert_eq!(lookup_service("nonexistent:svc"), None);
        assert_eq!(lookup_service(""), None);
    }

    #[test]
    fn lookup_command_and_service_command_cover_key_services_and_subinterfaces() {
        // sm: CMIF and TIPC
        assert_eq!(lookup_service_command("sm:", 0), Some("Initialize"));
        assert_eq!(lookup_service_command("sm:", 1), Some("GetService"));
        assert_eq!(
            lookup_command("sm::IUserInterface::tipc", 1),
            Some("GetService")
        );
        assert_eq!(
            lookup_command("sm::IUserInterface::tipc", 65100),
            Some("AtmosphereHasService")
        );

        // fsp-srv + sub-interfaces
        assert_eq!(
            lookup_service_command("fsp-srv", 1),
            Some("SetCurrentProcess")
        );
        assert_eq!(
            lookup_service_command("fsp-srv", 18),
            Some("OpenSdCardFileSystem")
        );
        assert_eq!(
            lookup_service_command("fsp-srv", 1005),
            Some("GetGlobalAccessLogMode")
        );
        assert_eq!(
            lookup_service_command("fsp-srv", 1006),
            Some("OutputAccessLogToSdCard")
        );
        assert_eq!(
            lookup_command("fsp-srv::IFileSystem", 0),
            Some("CreateFile")
        );
        assert_eq!(
            lookup_command("fsp-srv::IFileSystem", 2),
            Some("CreateDirectory")
        );
        assert_eq!(
            lookup_command("fsp-srv::IFileSystem", 12),
            Some("GetTotalSpaceSize")
        );
        assert_eq!(lookup_command("fsp-srv::IFile", 1), Some("Write"));
        assert_eq!(lookup_command("fsp-srv::IFile", 4), Some("GetSize"));
        assert_eq!(
            lookup_command("fsp-srv::IDirectory", 1),
            Some("GetEntryCount")
        );

        // set / set:sys
        assert_eq!(lookup_service_command("set", 0), Some("GetLanguageCode"));
        assert_eq!(
            lookup_service_command("set:sys", 3),
            Some("GetFirmwareVersion")
        );
        assert_eq!(
            lookup_service_command("set:sys", 68),
            Some("GetSerialNumber")
        );

        // time + clocks + tz
        assert_eq!(
            lookup_service_command("time:u", 20),
            Some("GetSharedMemoryNativeHandle")
        );
        assert_eq!(
            lookup_command("time::ISystemClock", 0),
            Some("GetCurrentTime")
        );
        assert_eq!(
            lookup_command("time::ISteadyClock", 100),
            Some("GetRtcValue")
        );
        assert_eq!(
            lookup_command("time::ITimeZoneService", 101),
            Some("ToCalendarTimeWithMyRule")
        );
    }

    #[test]
    fn lookup_command_covers_remaining_services_and_misses() {
        // appletOE / appletAE + sub-interfaces
        assert_eq!(
            lookup_service_command("appletOE", 0),
            Some("OpenApplicationProxy")
        );
        assert_eq!(
            lookup_service_command("appletOE", 10),
            Some("OpenApplicationProxyWithFlags")
        );
        assert_eq!(
            lookup_service_command("appletAE", 100),
            Some("OpenSystemAppletProxy")
        );
        assert_eq!(
            lookup_service_command("appletAE", 200),
            Some("OpenLibraryAppletProxyOld")
        );
        assert_eq!(
            lookup_service_command("appletAE", 201),
            Some("OpenLibraryAppletProxy")
        );
        assert_eq!(
            lookup_command("am::ICommonStateGetter", 5),
            Some("GetOperationMode")
        );
        assert_eq!(
            lookup_command("am::ISelfController", 40),
            Some("CreateManagedDisplayLayer")
        );
        assert_eq!(
            lookup_command("am::IApplicationFunctions", 40),
            Some("NotifyRunning")
        );

        // hid / apm / nvdrv / vi / pl:u / spsm / bpc / pcv / clkrst
        assert_eq!(
            lookup_service_command("hid", 0),
            Some("CreateAppletResource")
        );
        assert_eq!(
            lookup_service_command("hid", 109),
            Some("ActivateNpadWithRevision")
        );
        assert_eq!(
            lookup_service_command("hid", 122),
            Some("SetNpadJoyAssignmentModeSingleByDefault")
        );
        assert_eq!(
            lookup_command("hid::IAppletResource", 0),
            Some("GetSharedMemoryHandle")
        );
        assert_eq!(lookup_service_command("apm", 0), Some("OpenSession"));
        assert_eq!(
            lookup_command("apm::ISession", 0),
            Some("SetPerformanceConfiguration")
        );
        assert_eq!(lookup_service_command("nvdrv", 1), Some("Ioctl"));
        assert_eq!(lookup_service_command("vi:u", 0), Some("GetDisplayService"));
        assert_eq!(lookup_service_command("vi:s", 1), Some("GetDisplayService"));
        assert_eq!(lookup_service_command("vi:m", 2), Some("GetDisplayService"));
        assert_eq!(
            lookup_command("vi::IApplicationDisplayService", 5202),
            Some("GetDisplayVsyncEvent")
        );
        assert_eq!(
            lookup_service_command("pl:u", 4),
            Some("GetSharedMemoryNativeHandle")
        );
        assert_eq!(lookup_service_command("spsm", 0), Some("GetState"));
        assert_eq!(lookup_service_command("bpc", 0), Some("ShutdownSystem"));
        assert_eq!(lookup_service_command("pcv", 3), Some("GetClockRate"));
        assert_eq!(lookup_service_command("clkrst", 0), Some("OpenSession"));
        assert_eq!(
            lookup_command("clkrst::IClkrstSession", 7),
            Some("SetClockRate")
        );

        // Negative lookups
        assert_eq!(lookup_command("no::SuchInterface", 0), None);
        assert_eq!(lookup_command("sm::IUserInterface", 99999), None);
        assert_eq!(lookup_service_command("no-such-service", 0), None);
        assert_eq!(lookup_service_command("apm", 999), None);
    }
}
