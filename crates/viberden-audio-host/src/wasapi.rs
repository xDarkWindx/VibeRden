//! Windows WASAPI shared-mode event-driven audio output thread.
//!
//! Uses standard Windows Core Audio COM interfaces (`IMMDeviceEnumerator`, `IMMDevice`,
//! `IAudioClient`, `IAudioRenderClient`) with `AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM` so Windows
//! natively accepts 48 kHz 16-bit stereo PCM regardless of the host endpoint mix format.

use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, S_FALSE, S_OK, WAIT_OBJECT_0};
use windows_sys::Win32::Media::Audio::{
    AUDCLNT_E_DEVICE_INVALIDATED, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM,
    AUDCLNT_STREAMFLAGS_EVENTCALLBACK, AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
    MMDeviceEnumerator, WAVE_FORMAT_PCM, WAVEFORMATEX, eConsole, eRender,
};
use windows_sys::Win32::System::Com::{
    CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize,
};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent, WaitForSingleObject};
use windows_sys::core::{GUID, HRESULT};

use crate::mixer::{HOST_CHANNELS, HOST_SAMPLE_RATE, HostAudioMixer};

/// `CLSID_MMDeviceEnumerator` (`mmdeviceapi.h`).
static CLSID_MM_DEVICE_ENUMERATOR: GUID = MMDeviceEnumerator;
/// `IID_IMMDeviceEnumerator` (`mmdeviceapi.h`).
static IID_IMM_DEVICE_ENUMERATOR: GUID = GUID::from_u128(0xa956_64d2_9614_4f35_a746_de8d_b636_17e6);
/// `IID_IAudioClient` (`audioclient.h`).
static IID_I_AUDIO_CLIENT: GUID = GUID::from_u128(0x1cb9_ad4c_dbfa_4c32_b178_c2f5_68a7_03b2);
/// `IID_IAudioRenderClient` (`audioclient.h`).
static IID_I_AUDIO_RENDER_CLIENT: GUID = GUID::from_u128(0xf294_acfc_3146_4483_a7bf_addc_a7c2_60e2);

/// Requested WASAPI shared-mode buffer duration in 100 ns ticks (`40 ms`).
const BUFFER_DURATION_100NS: i64 = 400_000;

#[inline]
const fn succeeded(hr: HRESULT) -> bool {
    hr >= 0
}

#[repr(C)]
struct IUnknownVtbl {
    query_interface:
        unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

#[repr(C)]
struct IMMDeviceEnumeratorVtbl {
    base: IUnknownVtbl,
    enum_audio_endpoints:
        unsafe extern "system" fn(*mut c_void, i32, u32, *mut *mut c_void) -> HRESULT,
    get_default_audio_endpoint:
        unsafe extern "system" fn(*mut c_void, i32, i32, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct IMMDeviceVtbl {
    base: IUnknownVtbl,
    activate: unsafe extern "system" fn(
        *mut c_void,
        *const GUID,
        u32,
        *mut c_void,
        *mut *mut c_void,
    ) -> HRESULT,
}

#[repr(C)]
struct IAudioClientVtbl {
    base: IUnknownVtbl,
    initialize: unsafe extern "system" fn(
        *mut c_void,
        i32,
        u32,
        i64,
        i64,
        *const WAVEFORMATEX,
        *const GUID,
    ) -> HRESULT,
    get_buffer_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    get_stream_latency: unsafe extern "system" fn(*mut c_void, *mut i64) -> HRESULT,
    get_current_padding: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    is_format_supported: unsafe extern "system" fn(
        *mut c_void,
        i32,
        *const WAVEFORMATEX,
        *mut *mut WAVEFORMATEX,
    ) -> HRESULT,
    get_mix_format: unsafe extern "system" fn(*mut c_void, *mut *mut WAVEFORMATEX) -> HRESULT,
    get_device_period: unsafe extern "system" fn(*mut c_void, *mut i64, *mut i64) -> HRESULT,
    start: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    stop: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    reset: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    set_event_handle: unsafe extern "system" fn(*mut c_void, HANDLE) -> HRESULT,
    get_service: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct IAudioRenderClientVtbl {
    base: IUnknownVtbl,
    get_buffer: unsafe extern "system" fn(*mut c_void, u32, *mut *mut u8) -> HRESULT,
    release_buffer: unsafe extern "system" fn(*mut c_void, u32, u32) -> HRESULT,
}

/// RAII wrapper for a non-null COM interface pointer.
struct ComPtr(*mut c_void);

impl ComPtr {
    #[inline]
    fn as_raw(&self) -> *mut c_void {
        self.0
    }
}

impl Drop for ComPtr {
    fn drop(&mut self) {
        if self.0.is_null() {
            return;
        }
        // SAFETY: `self.0` is a valid non-null COM object whose first field points to `IUnknownVtbl`.
        let vtbl_ptr = unsafe { *(self.0.cast::<*const IUnknownVtbl>()) };
        if vtbl_ptr.is_null() {
            return;
        }
        // SAFETY: `vtbl_ptr` is the static COM vtable owned by the COM server for `self.0`.
        let release_fn = unsafe { (*vtbl_ptr).release };
        // SAFETY: invokes `IUnknown::Release` exactly once when dropping this unique `ComPtr`.
        let _ = unsafe { release_fn(self.0) };
        self.0 = null_mut();
    }
}

/// RAII wrapper for a Win32 `HANDLE` event.
struct WinEvent(HANDLE);

// SAFETY: Win32 event handles are thread-safe kernel objects that may be signalled from any thread.
unsafe impl Send for WinEvent {}
// SAFETY: Win32 `SetEvent` is safe to invoke concurrently across threads on a live handle.
unsafe impl Sync for WinEvent {}

impl WinEvent {
    fn create() -> Result<Self, String> {
        // SAFETY: creating an unnamed auto-reset event with default security attributes.
        let handle = unsafe { CreateEventW(null(), 0, 0, null()) };
        if handle.is_null() {
            return Err(String::from("CreateEventW failed"));
        }
        Ok(Self(handle))
    }

    fn signal(&self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` is a valid live Win32 event handle owned by `self`.
            let _ = unsafe { SetEvent(self.0) };
        }
    }
}

impl Drop for WinEvent {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` is exclusively owned by `self` and closed once on drop.
            let _ = unsafe { CloseHandle(self.0) };
            self.0 = null_mut();
        }
    }
}

struct WasapiSession {
    // Drop order: render_client -> audio_client -> device -> enumerator.
    render_client: ComPtr,
    audio_client: ComPtr,
    _device: ComPtr,
    _enumerator: ComPtr,
    buffer_frames: u32,
    scratch: Vec<i16>,
}

impl WasapiSession {
    fn open(event_handle: HANDLE) -> Result<Self, String> {
        let mut enum_raw: *mut c_void = null_mut();
        // SAFETY: `MMDeviceEnumerator` and `IID_IMM_DEVICE_ENUMERATOR` are valid COM GUIDs;
        // `enum_raw` receives an owning `IMMDeviceEnumerator` interface pointer on success.
        let hr = unsafe {
            CoCreateInstance(
                &raw const CLSID_MM_DEVICE_ENUMERATOR,
                null_mut(),
                CLSCTX_ALL,
                &raw const IID_IMM_DEVICE_ENUMERATOR,
                &raw mut enum_raw,
            )
        };
        if !succeeded(hr) || enum_raw.is_null() {
            return Err(format!("CoCreateInstance(MMDeviceEnumerator) failed: 0x{hr:08x}"));
        }
        let enumerator = ComPtr(enum_raw);

        // SAFETY: `enumerator.as_raw()` is a valid `IMMDeviceEnumerator` COM object.
        let enum_vtbl = unsafe { *(enumerator.as_raw().cast::<*const IMMDeviceEnumeratorVtbl>()) };
        // SAFETY: `enum_vtbl` points to the valid static `IMMDeviceEnumeratorVtbl`.
        let get_default_fn = unsafe { (*enum_vtbl).get_default_audio_endpoint };
        let mut dev_raw: *mut c_void = null_mut();
        // SAFETY: invokes `IMMDeviceEnumerator::GetDefaultAudioEndpoint(eRender, eConsole)`.
        let hr = unsafe { get_default_fn(enumerator.as_raw(), eRender, eConsole, &raw mut dev_raw) };
        if !succeeded(hr) || dev_raw.is_null() {
            return Err(format!("GetDefaultAudioEndpoint failed: 0x{hr:08x}"));
        }
        let device = ComPtr(dev_raw);

        // SAFETY: `device.as_raw()` is a valid `IMMDevice` COM object.
        let dev_vtbl = unsafe { *(device.as_raw().cast::<*const IMMDeviceVtbl>()) };
        // SAFETY: `dev_vtbl` points to the valid static `IMMDeviceVtbl`.
        let activate_fn = unsafe { (*dev_vtbl).activate };
        let mut client_raw: *mut c_void = null_mut();
        // SAFETY: activates `IAudioClient` on the default render endpoint.
        let hr = unsafe {
            activate_fn(
                device.as_raw(),
                &raw const IID_I_AUDIO_CLIENT,
                CLSCTX_ALL,
                null_mut(),
                &raw mut client_raw,
            )
        };
        if !succeeded(hr) || client_raw.is_null() {
            return Err(format!("IMMDevice::Activate(IAudioClient) failed: 0x{hr:08x}"));
        }
        let audio_client = ComPtr(client_raw);

        let block_align = u16::try_from(HOST_CHANNELS.saturating_mul(2)).unwrap_or(4);
        let fmt = WAVEFORMATEX {
            wFormatTag: u16::try_from(WAVE_FORMAT_PCM).unwrap_or(1),
            nChannels: u16::try_from(HOST_CHANNELS).unwrap_or(2),
            nSamplesPerSec: HOST_SAMPLE_RATE,
            nAvgBytesPerSec: HOST_SAMPLE_RATE.saturating_mul(u32::from(block_align)),
            nBlockAlign: block_align,
            wBitsPerSample: 16,
            cbSize: 0,
        };
        let stream_flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK
            | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
            | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;

        // SAFETY: `audio_client.as_raw()` is a valid `IAudioClient` COM object.
        let client_vtbl = unsafe { *(audio_client.as_raw().cast::<*const IAudioClientVtbl>()) };
        // SAFETY: `client_vtbl` points to the valid static `IAudioClientVtbl`.
        let init_fn = unsafe { (*client_vtbl).initialize };
        // SAFETY: initializes `IAudioClient` in shared mode with stack-pinned `WAVEFORMATEX`.
        let hr = unsafe {
            init_fn(
                audio_client.as_raw(),
                AUDCLNT_SHAREMODE_SHARED,
                stream_flags,
                BUFFER_DURATION_100NS,
                0,
                &raw const fmt,
                null(),
            )
        };
        if !succeeded(hr) {
            return Err(format!("IAudioClient::Initialize failed: 0x{hr:08x}"));
        }

        // SAFETY: `client_vtbl` points to the valid static `IAudioClientVtbl`.
        let set_event_fn = unsafe { (*client_vtbl).set_event_handle };
        // SAFETY: binds our live Win32 event handle to the initialized `IAudioClient`.
        let hr = unsafe { set_event_fn(audio_client.as_raw(), event_handle) };
        if !succeeded(hr) {
            return Err(format!("IAudioClient::SetEventHandle failed: 0x{hr:08x}"));
        }

        // SAFETY: `client_vtbl` points to the valid static `IAudioClientVtbl`.
        let get_buf_size_fn = unsafe { (*client_vtbl).get_buffer_size };
        let mut buffer_frames = 0_u32;
        // SAFETY: queries allocated endpoint buffer length in stereo frames.
        let hr = unsafe { get_buf_size_fn(audio_client.as_raw(), &raw mut buffer_frames) };
        if !succeeded(hr) || buffer_frames == 0 {
            return Err(format!("IAudioClient::GetBufferSize failed: 0x{hr:08x}"));
        }

        // SAFETY: `client_vtbl` points to the valid static `IAudioClientVtbl`.
        let get_service_fn = unsafe { (*client_vtbl).get_service };
        let mut render_raw: *mut c_void = null_mut();
        // SAFETY: requests `IAudioRenderClient` from the initialized `IAudioClient`.
        let hr = unsafe {
            get_service_fn(
                audio_client.as_raw(),
                &raw const IID_I_AUDIO_RENDER_CLIENT,
                &raw mut render_raw,
            )
        };
        if !succeeded(hr) || render_raw.is_null() {
            return Err(format!(
                "IAudioClient::GetService(IAudioRenderClient) failed: 0x{hr:08x}"
            ));
        }
        let render_client = ComPtr(render_raw);

        // Pre-fill buffer with silence before calling `Start()`.
        let scratch_len = usize::try_from(buffer_frames)
            .unwrap_or(0)
            .saturating_mul(HOST_CHANNELS);
        let mut session = Self {
            render_client,
            audio_client,
            _device: device,
            _enumerator: enumerator,
            buffer_frames,
            scratch: vec![0_i16; scratch_len],
        };
        session.fill_silence()?;

        // SAFETY: `session.audio_client.as_raw()` is a valid initialized `IAudioClient`.
        let client_vtbl =
            unsafe { *(session.audio_client.as_raw().cast::<*const IAudioClientVtbl>()) };
        // SAFETY: `client_vtbl` points to the valid static `IAudioClientVtbl`.
        let start_fn = unsafe { (*client_vtbl).start };
        // SAFETY: starts WASAPI playback after pre-filling the endpoint buffer.
        let hr = unsafe { start_fn(session.audio_client.as_raw()) };
        if !succeeded(hr) {
            return Err(format!("IAudioClient::Start failed: 0x{hr:08x}"));
        }
        Ok(session)
    }

    fn fill_silence(&mut self) -> Result<(), String> {
        // SAFETY: `self.render_client.as_raw()` is a valid `IAudioRenderClient`.
        let render_vtbl =
            unsafe { *(self.render_client.as_raw().cast::<*const IAudioRenderClientVtbl>()) };
        // SAFETY: `render_vtbl` points to the valid static `IAudioRenderClientVtbl`.
        let get_buf_fn = unsafe { (*render_vtbl).get_buffer };
        let mut data_ptr: *mut u8 = null_mut();
        // SAFETY: requests the full initial buffer before `Start()`.
        let hr = unsafe {
            get_buf_fn(
                self.render_client.as_raw(),
                self.buffer_frames,
                &raw mut data_ptr,
            )
        };
        if !succeeded(hr) || data_ptr.is_null() {
            return Err(format!("IAudioRenderClient::GetBuffer(init) failed: 0x{hr:08x}"));
        }
        let byte_len = usize::try_from(self.buffer_frames)
            .unwrap_or(0)
            .saturating_mul(HOST_CHANNELS)
            .saturating_mul(2);
        // SAFETY: `data_ptr` is valid for `buffer_frames * 2 * sizeof(i16)` bytes until `ReleaseBuffer`.
        unsafe { core::ptr::write_bytes(data_ptr, 0, byte_len) };
        // SAFETY: `render_vtbl` points to the valid static `IAudioRenderClientVtbl`.
        let rel_buf_fn = unsafe { (*render_vtbl).release_buffer };
        // SAFETY: releases the zero-filled initial buffer to WASAPI.
        let hr = unsafe { rel_buf_fn(self.render_client.as_raw(), self.buffer_frames, 0) };
        if !succeeded(hr) {
            return Err(format!(
                "IAudioRenderClient::ReleaseBuffer(init) failed: 0x{hr:08x}"
            ));
        }
        Ok(())
    }

    /// Pumps available endpoint frames from `mixer`. Returns `Err(hr)` on stream error/invalidation.
    fn pump(&mut self, mixer: &HostAudioMixer) -> Result<(), HRESULT> {
        // SAFETY: `self.audio_client.as_raw()` is a valid `IAudioClient`.
        let client_vtbl = unsafe { *(self.audio_client.as_raw().cast::<*const IAudioClientVtbl>()) };
        // SAFETY: `client_vtbl` points to the valid static `IAudioClientVtbl`.
        let get_pad_fn = unsafe { (*client_vtbl).get_current_padding };
        let mut padding = 0_u32;
        // SAFETY: queries unread frames currently queued in the WASAPI endpoint buffer.
        let hr = unsafe { get_pad_fn(self.audio_client.as_raw(), &raw mut padding) };
        if !succeeded(hr) {
            return Err(hr);
        }
        let avail = self.buffer_frames.saturating_sub(padding);
        if avail == 0 {
            return Ok(());
        }

        // SAFETY: `self.render_client.as_raw()` is a valid `IAudioRenderClient`.
        let render_vtbl =
            unsafe { *(self.render_client.as_raw().cast::<*const IAudioRenderClientVtbl>()) };
        // SAFETY: `render_vtbl` points to the valid static `IAudioRenderClientVtbl`.
        let get_buf_fn = unsafe { (*render_vtbl).get_buffer };
        let mut data_ptr: *mut u8 = null_mut();
        // SAFETY: acquires `avail` stereo `i16` frames from the WASAPI render client.
        let hr = unsafe { get_buf_fn(self.render_client.as_raw(), avail, &raw mut data_ptr) };
        if !succeeded(hr) || data_ptr.is_null() {
            return Err(hr);
        }

        let sample_count = usize::try_from(avail)
            .unwrap_or(0)
            .saturating_mul(HOST_CHANNELS);
        if self.scratch.len() < sample_count {
            self.scratch.resize(sample_count, 0);
        }
        if let Some(mix_slice) = self.scratch.get_mut(..sample_count) {
            mixer.render_mixed_i16(mix_slice);
            let byte_len = sample_count.saturating_mul(2);
            // SAFETY: `data_ptr` is valid for `avail * HOST_CHANNELS * 2` writable bytes until
            // `ReleaseBuffer`, and does not overlap `self.scratch`.
            unsafe {
                core::ptr::copy_nonoverlapping(mix_slice.as_ptr().cast::<u8>(), data_ptr, byte_len);
            }
        }

        // SAFETY: `render_vtbl` points to the valid static `IAudioRenderClientVtbl`.
        let rel_buf_fn = unsafe { (*render_vtbl).release_buffer };
        // SAFETY: submits the written `avail` frames back to WASAPI.
        let hr = unsafe { rel_buf_fn(self.render_client.as_raw(), avail, 0) };
        if !succeeded(hr) {
            return Err(hr);
        }
        Ok(())
    }
}

impl Drop for WasapiSession {
    fn drop(&mut self) {
        if !self.audio_client.as_raw().is_null() {
            // SAFETY: `self.audio_client.as_raw()` is a valid `IAudioClient`.
            let client_vtbl =
                unsafe { *(self.audio_client.as_raw().cast::<*const IAudioClientVtbl>()) };
            if !client_vtbl.is_null() {
                // SAFETY: `client_vtbl` points to the valid static `IAudioClientVtbl`.
                let stop_fn = unsafe { (*client_vtbl).stop };
                // SAFETY: stops playback cleanly before COM pointers are released.
                let _ = unsafe { stop_fn(self.audio_client.as_raw()) };
            }
        }
    }
}

/// Active WASAPI playback thread guard. Stops and joins cleanly on drop.
pub(crate) struct WasapiThread {
    stop: Arc<AtomicBool>,
    wake_event: Arc<WinEvent>,
    join: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for WasapiThread {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WasapiThread")
            .field("running", &self.join.is_some())
            .finish_non_exhaustive()
    }
}

impl WasapiThread {
    pub(crate) fn spawn(mixer: Arc<HostAudioMixer>) -> Result<Self, String> {
        let stop = Arc::new(AtomicBool::new(false));
        let wake_event = Arc::new(WinEvent::create()?);
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);

        let stop_bg = Arc::clone(&stop);
        let event_bg = Arc::clone(&wake_event);
        let join = thread::Builder::new()
            .name(String::from("viberden-wasapi"))
            .spawn(move || {
                run_wasapi_loop(&mixer, &stop_bg, &event_bg, &tx);
            })
            .map_err(|err| format!("failed to spawn WASAPI thread: {err}"))?;

        match rx.recv_timeout(Duration::from_secs(3)) {
            Ok(Ok(())) => Ok(Self {
                stop,
                wake_event,
                join: Some(join),
            }),
            Ok(Err(err)) => {
                stop.store(true, Ordering::Release);
                wake_event.signal();
                let _ = join.join();
                Err(err)
            }
            Err(_) => {
                stop.store(true, Ordering::Release);
                wake_event.signal();
                let _ = join.join();
                Err(String::from("WASAPI initialization timed out"))
            }
        }
    }
}

impl Drop for WasapiThread {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.wake_event.signal();
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

fn run_wasapi_loop(
    mixer: &HostAudioMixer,
    stop: &AtomicBool,
    event: &WinEvent,
    init_tx: &std::sync::mpsc::SyncSender<Result<(), String>>,
) {
    // SAFETY: initializes COM apartment on this dedicated background thread.
    let com_hr = unsafe { CoInitializeEx(null(), u32::try_from(COINIT_MULTITHREADED).unwrap_or(0)) };
    let need_uninit = com_hr == S_OK || com_hr == S_FALSE;
    if !succeeded(com_hr) && !need_uninit {
        let _ = init_tx.send(Err(format!("CoInitializeEx failed: 0x{com_hr:08x}")));
        return;
    }

    let mut session = match WasapiSession::open(event.0) {
        Ok(s) => {
            let _ = init_tx.send(Ok(()));
            Some(s)
        }
        Err(err) => {
            let _ = init_tx.send(Err(err));
            if need_uninit {
                // SAFETY: pairs with successful `CoInitializeEx` on this thread.
                unsafe { CoUninitialize() };
            }
            return;
        }
    };

    while !stop.load(Ordering::Acquire) {
        if let Some(active) = session.as_mut() {
            // SAFETY: waits up to 50 ms on our live Win32 event handle.
            let wait = unsafe { WaitForSingleObject(event.0, 50) };
            if stop.load(Ordering::Acquire) {
                break;
            }
            if (wait == WAIT_OBJECT_0 || wait == 0x0000_0102)
                && let Err(hr) = active.pump(mixer)
            {
                session = None;
                if hr == AUDCLNT_E_DEVICE_INVALIDATED {
                    thread::sleep(Duration::from_millis(200));
                } else {
                    thread::sleep(Duration::from_millis(500));
                }
            }
        } else {
            // Attempt automatic recovery after default audio endpoint changes.
            thread::sleep(Duration::from_millis(250));
            if stop.load(Ordering::Acquire) {
                break;
            }
            if let Ok(reopened) = WasapiSession::open(event.0) {
                session = Some(reopened);
            }
        }
    }

    drop(session);
    if need_uninit {
        // SAFETY: pairs with successful `CoInitializeEx` on this thread after all COM objects dropped.
        unsafe { CoUninitialize() };
    }
}
