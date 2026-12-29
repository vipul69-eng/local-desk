use serde::Serialize;
use std::sync::{Mutex, OnceLock};
use tauri::{AppHandle, Emitter};

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct VoiceStatus {
    pub native_stt_supported: bool,
    pub native_tts_supported: bool,
    pub mic_permission: bool,
    pub speech_permission: bool,
    pub mic_status: String,
    pub speech_status: String,
    pub on_device_stt_available: bool,
    pub platform: String,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct VoiceTranscriptPayload {
    pub window_label: String,
    pub text: String,
    pub is_final: bool,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct VoiceLevelPayload {
    pub window_label: String,
    pub level: f32,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct VoiceTtsStatePayload {
    pub window_label: String,
    pub speaking: bool,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct VoiceErrorPayload {
    pub window_label: String,
    pub message: String,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct VoiceBargeInPayload {
    pub window_label: String,
}

#[derive(Default)]
struct VoiceRoutingState {
    stt_window: String,
    tts_window: String,
}

static APP_HANDLE_CELL: OnceLock<AppHandle> = OnceLock::new();
static ROUTING_STATE: OnceLock<Mutex<VoiceRoutingState>> = OnceLock::new();

fn routing_lock() -> &'static Mutex<VoiceRoutingState> {
    ROUTING_STATE.get_or_init(|| {
        Mutex::new(VoiceRoutingState {
            stt_window: "main".into(),
            tts_window: "main".into(),
        })
    })
}

pub fn init_voice_bridge(app: &AppHandle) {
    let _ = APP_HANDLE_CELL.set(app.clone());
    platform_register_callback();
}

pub fn active_stt_window() -> String {
    routing_lock()
        .lock()
        .map(|s| s.stt_window.clone())
        .unwrap_or_else(|_| "main".into())
}

pub fn active_tts_window() -> String {
    routing_lock()
        .lock()
        .map(|s| s.tts_window.clone())
        .unwrap_or_else(|_| "main".into())
}

pub fn stop_voice_for_window_sync(window_label: &str) {
    let (stop_stt, stop_tts) = routing_lock()
        .lock()
        .map(|s| (s.stt_window == window_label, s.tts_window == window_label))
        .unwrap_or((false, false));

    if stop_stt {
        platform_cancel_listening();
    }
    if stop_tts {
        platform_stop_speaking(false, 0);
    }
}

pub fn stop_all_voice_sync() {
    platform_cancel_listening();
    platform_stop_speaking(false, 0);
}

/// Strips Markdown syntax, citations, URLs, and fenced code blocks so spoken TTS reads cleanly.
pub fn sanitize_text_for_speech(raw: &str) -> String {
    if raw.trim().is_empty() {
        return String::new();
    }

    let mut without_fences = String::with_capacity(raw.len());
    let mut rest = raw;
    let mut replaced_fence = false;
    while let Some(open_idx) = rest.find("```") {
        without_fences.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + 3..];
        if let Some(close_idx) = after_open.find("```") {
            if !replaced_fence {
                without_fences.push_str(" See the code snippet in chat. ");
                replaced_fence = true;
            }
            rest = &after_open[close_idx + 3..];
        } else {
            rest = "";
            break;
        }
    }
    without_fences.push_str(rest);

    let mut link_cleaned = String::with_capacity(without_fences.len());
    let chars: Vec<char> = without_fences.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '[' {
            if let Some(rel_close) = chars[i + 1..].iter().position(|&c| c == ']') {
                let close_idx = i + 1 + rel_close;
                let inner: String = chars[i + 1..close_idx].iter().collect();

                if close_idx + 1 < chars.len() && chars[close_idx + 1] == '(' {
                    if let Some(rel_paren) = chars[close_idx + 2..].iter().position(|&c| c == ')')
                    {
                        link_cleaned.push_str(&inner);
                        i = close_idx + 2 + rel_paren + 1;
                        continue;
                    }
                }

                let lower_inner = inner.to_lowercase();
                if lower_inner.contains(".pdf")
                    || lower_inner.contains(".docx")
                    || lower_inner.contains("p. ")
                    || lower_inner.contains("page ")
                {
                    i = close_idx + 1;
                    continue;
                }
            }
        }
        link_cleaned.push(chars[i]);
        i += 1;
    }

    let mut cleaned_lines = Vec::new();
    for line in link_cleaned.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed
            .chars()
            .all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\t'))
        {
            continue;
        }

        let stripped_prefix = trimmed
            .trim_start_matches('#')
            .trim_start_matches('>')
            .trim_start();
        let stripped_bullet = stripped_prefix
            .strip_prefix("- ")
            .or_else(|| stripped_prefix.strip_prefix("* "))
            .or_else(|| stripped_prefix.strip_prefix("• "))
            .unwrap_or(stripped_prefix);

        let line_no_symbols: String = stripped_bullet
            .chars()
            .map(|c| match c {
                '*' | '_' | '`' | '~' => ' ',
                '|' => ',',
                _ => c,
            })
            .collect();

        let words: Vec<&str> = line_no_symbols
            .split_whitespace()
            .filter(|w| !w.starts_with("http://") && !w.starts_with("https://"))
            .collect();

        if !words.is_empty() {
            cleaned_lines.push(words.join(" "));
        }
    }

    cleaned_lines.join(". ").replace("..", ".").trim().to_string()
}

// ---------------- TAURI COMMANDS ----------------

#[tauri::command]
pub async fn check_voice_status(
    app: AppHandle,
    prompt: Option<bool>,
) -> Result<VoiceStatus, String> {
    init_voice_bridge(&app);
    let prompt_if_needed = prompt.unwrap_or(false);
    tokio::task::spawn_blocking(move || platform_check_status(prompt_if_needed))
        .await
        .map_err(|e| format!("Voice status check failed: {e}"))
}

#[tauri::command]
pub async fn open_voice_permission_settings(permission: Option<String>) -> Result<(), String> {
    tokio::task::spawn_blocking(move || platform_open_settings(permission.as_deref()))
        .await
        .map_err(|e| format!("Failed opening voice permission settings: {e}"))?
}

#[tauri::command]
pub async fn start_voice_listening(
    app: AppHandle,
    window_label: String,
    language: Option<String>,
    continuous: Option<bool>,
    interrupt_tts: Option<bool>,
) -> Result<bool, String> {
    // Ok(true) means the microphone is running with system echo cancellation, so the assistant's
    // own speech is removed from the mic signal before it reaches speech recognition.
    init_voice_bridge(&app);
    if let Ok(mut route) = routing_lock().lock() {
        route.stt_window = window_label;
    }
    let lang = language.unwrap_or_else(|| "English".into());
    let is_continuous = continuous.unwrap_or(true);
    let should_interrupt = interrupt_tts.unwrap_or(false);
    tokio::task::spawn_blocking(move || {
        platform_start_listening(&lang, is_continuous, should_interrupt)
    })
    .await
    .map_err(|e| format!("Voice listener worker failed: {e}"))?
}

#[tauri::command]
pub async fn stop_voice_listening() -> Result<(), String> {
    tokio::task::spawn_blocking(platform_stop_listening)
        .await
        .map_err(|e| format!("Failed stopping voice listener: {e}"))
}

#[tauri::command]
pub async fn cancel_voice_listening() -> Result<(), String> {
    tokio::task::spawn_blocking(platform_cancel_listening)
        .await
        .map_err(|e| format!("Failed cancelling voice listener: {e}"))
}

#[tauri::command]
pub async fn speak_text(
    app: AppHandle,
    window_label: String,
    text: String,
    language: Option<String>,
    interrupt: Option<bool>,
    rate: Option<f32>,
    epoch: Option<u64>,
) -> Result<bool, String> {
    init_voice_bridge(&app);
    let cleaned = sanitize_text_for_speech(&text);
    if cleaned.is_empty() {
        return Ok(true);
    }
    if let Ok(mut route) = routing_lock().lock() {
        route.tts_window = window_label;
    }
    let lang = language.unwrap_or_else(|| "English".into());
    let should_interrupt = interrupt.unwrap_or(false);
    let rate_mult = rate.unwrap_or(1.03);
    let tts_epoch = epoch.unwrap_or(0);

    tokio::task::spawn_blocking(move || {
        platform_speak(&cleaned, &lang, should_interrupt, rate_mult, tts_epoch)
    })
    .await
    .map_err(|e| format!("TTS worker failed: {e}"))
}

#[tauri::command]
pub async fn stop_speaking(
    for_barge_in: Option<bool>,
    epoch: Option<u64>,
) -> Result<(), String> {
    let barge_in = for_barge_in.unwrap_or(false);
    let tts_epoch = epoch.unwrap_or(0);
    tokio::task::spawn_blocking(move || platform_stop_speaking(barge_in, tts_epoch))
        .await
        .map_err(|e| format!("Failed stopping speech synthesis: {e}"))
}

// ---------------- PLATFORM BACKEND: macOS ----------------

#[cfg(target_os = "macos")]
mod macos_impl {
    use super::{
        active_stt_window, active_tts_window, VoiceBargeInPayload, VoiceErrorPayload,
        VoiceLevelPayload, VoiceStatus, VoiceTranscriptPayload, VoiceTtsStatePayload,
        APP_HANDLE_CELL,
    };
    use std::ffi::{CStr, CString};
    use std::os::raw::{c_char, c_int};
    use std::sync::Once;
    use tauri::Emitter;

    type MacVoiceEventCb = extern "C" fn(c_int, *const c_char, f32);

    extern "C" {
        fn macos_voice_set_callback(cb: MacVoiceEventCb);
        fn macos_voice_check_status(
            prompt_if_needed: bool,
            out_mic_ok: *mut bool,
            out_speech_ok: *mut bool,
            out_on_device_available: *mut bool,
            out_mic_auth_code: *mut c_int,
            out_speech_auth_code: *mut c_int,
        );
        fn macos_voice_open_settings(kind_utf8: *const c_char) -> bool;
        fn macos_voice_start_listening(
            lang_utf8: *const c_char,
            continuous_mode: bool,
            interrupt_tts: bool,
            out_echo_cancelling: *mut bool,
            out_error: *mut *mut c_char,
        ) -> bool;
        fn macos_voice_stop_listening();
        fn macos_voice_cancel_listening();
        fn macos_voice_speak(
            text_utf8: *const c_char,
            lang_utf8: *const c_char,
            interrupt: bool,
            rate_multiplier: f32,
            epoch: u64,
        );
        fn macos_voice_stop_speaking(for_barge_in: bool, epoch: u64);
        fn macos_voice_free_string(ptr: *mut c_char);
    }

    static REGISTER_CB_ONCE: Once = Once::new();

    fn auth_code_to_str(code: c_int) -> &'static str {
        match code {
            3 => "authorized",
            2 => "denied",
            1 => "restricted",
            _ => "not_determined",
        }
    }

    extern "C" fn handle_macos_voice_event(
        event_type: c_int,
        text_ptr: *const c_char,
        level: f32,
    ) {
        let Some(app) = APP_HANDLE_CELL.get() else {
            return;
        };

        let text = if text_ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(text_ptr).to_string_lossy().into_owned() }
        };

        match event_type {
            1 => {
                let win = active_stt_window();
                let _ = app.emit(
                    "voice-transcript",
                    VoiceTranscriptPayload {
                        window_label: win,
                        text,
                        is_final: false,
                    },
                );
            }
            2 => {
                let win = active_stt_window();
                let _ = app.emit(
                    "voice-transcript",
                    VoiceTranscriptPayload {
                        window_label: win,
                        text,
                        is_final: true,
                    },
                );
            }
            3 => {
                let win = active_stt_window();
                let _ = app.emit(
                    "voice-level",
                    VoiceLevelPayload {
                        window_label: win,
                        level,
                    },
                );
            }
            4 => {
                let win = active_stt_window();
                let _ = app.emit(
                    "voice-error",
                    VoiceErrorPayload {
                        window_label: win,
                        message: text,
                    },
                );
            }
            5 => {
                let win = active_tts_window();
                let _ = app.emit(
                    "voice-tts-state",
                    VoiceTtsStatePayload {
                        window_label: win,
                        speaking: true,
                    },
                );
            }
            6 => {
                let win = active_tts_window();
                let _ = app.emit(
                    "voice-tts-state",
                    VoiceTtsStatePayload {
                        window_label: win,
                        speaking: false,
                    },
                );
            }
            7 => {
                let win = active_stt_window();
                let _ = app.emit(
                    "voice-barge-in",
                    VoiceBargeInPayload { window_label: win },
                );
            }
            _ => {}
        }
    }

    pub fn register_callback() {
        REGISTER_CB_ONCE.call_once(|| unsafe {
            macos_voice_set_callback(handle_macos_voice_event);
        });
    }

    pub fn check_status(prompt_if_needed: bool) -> VoiceStatus {
        register_callback();
        let mut mic_ok = false;
        let mut speech_ok = false;
        let mut on_device = false;
        let mut mic_code: c_int = 0;
        let mut speech_code: c_int = 0;
        unsafe {
            macos_voice_check_status(
                prompt_if_needed,
                &mut mic_ok,
                &mut speech_ok,
                &mut on_device,
                &mut mic_code,
                &mut speech_code,
            );
        }
        VoiceStatus {
            native_stt_supported: true,
            native_tts_supported: true,
            mic_permission: mic_ok,
            speech_permission: speech_ok,
            mic_status: auth_code_to_str(mic_code).into(),
            speech_status: auth_code_to_str(speech_code).into(),
            on_device_stt_available: on_device,
            platform: "macos".into(),
        }
    }

    pub fn open_settings(kind: Option<&str>) -> Result<(), String> {
        let c_kind = CString::new(kind.unwrap_or("microphone"))
            .unwrap_or_else(|_| CString::new("microphone").unwrap());
        let ok = unsafe { macos_voice_open_settings(c_kind.as_ptr()) };
        if ok {
            Ok(())
        } else {
            Err("Could not open macOS Privacy & Security settings.".into())
        }
    }

    pub fn start_listening(
        lang: &str,
        continuous: bool,
        interrupt_tts: bool,
    ) -> Result<bool, String> {
        register_callback();
        let c_lang = CString::new(lang).unwrap_or_else(|_| CString::new("English").unwrap());
        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        let mut echo_cancelling = false;
        let ok = unsafe {
            macos_voice_start_listening(
                c_lang.as_ptr(),
                continuous,
                interrupt_tts,
                &mut echo_cancelling,
                &mut err_ptr,
            )
        };
        if ok {
            Ok(echo_cancelling)
        } else {
            let msg = if err_ptr.is_null() {
                "Could not start macOS microphone recognition.".to_string()
            } else {
                unsafe {
                    let s = CStr::from_ptr(err_ptr).to_string_lossy().into_owned();
                    macos_voice_free_string(err_ptr);
                    s
                }
            };
            Err(msg)
        }
    }

    pub fn stop_listening() {
        unsafe {
            macos_voice_stop_listening();
        }
    }

    pub fn cancel_listening() {
        unsafe {
            macos_voice_cancel_listening();
        }
    }

    pub fn speak(text: &str, lang: &str, interrupt: bool, rate: f32, epoch: u64) -> bool {
        register_callback();
        let Ok(c_text) = CString::new(text) else {
            return true;
        };
        let c_lang = CString::new(lang).unwrap_or_else(|_| CString::new("English").unwrap());
        unsafe {
            macos_voice_speak(c_text.as_ptr(), c_lang.as_ptr(), interrupt, rate, epoch);
        }
        true
    }

    pub fn stop_speaking(for_barge_in: bool, epoch: u64) {
        unsafe {
            macos_voice_stop_speaking(for_barge_in, epoch);
        }
    }
}

#[cfg(target_os = "macos")]
fn platform_register_callback() {
    macos_impl::register_callback();
}

#[cfg(target_os = "macos")]
fn platform_check_status(prompt_if_needed: bool) -> VoiceStatus {
    macos_impl::check_status(prompt_if_needed)
}

#[cfg(target_os = "macos")]
fn platform_open_settings(kind: Option<&str>) -> Result<(), String> {
    macos_impl::open_settings(kind)
}

#[cfg(target_os = "macos")]
fn platform_start_listening(
    lang: &str,
    continuous: bool,
    interrupt_tts: bool,
) -> Result<bool, String> {
    macos_impl::start_listening(lang, continuous, interrupt_tts)
}

#[cfg(target_os = "macos")]
fn platform_stop_listening() {
    macos_impl::stop_listening();
}

#[cfg(target_os = "macos")]
fn platform_cancel_listening() {
    macos_impl::cancel_listening();
}

#[cfg(target_os = "macos")]
fn platform_speak(text: &str, lang: &str, interrupt: bool, rate: f32, epoch: u64) -> bool {
    macos_impl::speak(text, lang, interrupt, rate, epoch)
}

#[cfg(target_os = "macos")]
fn platform_stop_speaking(for_barge_in: bool, epoch: u64) {
    macos_impl::stop_speaking(for_barge_in, epoch);
}

// ---------------- PLATFORM BACKEND: Windows & Linux (WebView Speech Fallback) ----------------

#[cfg(not(target_os = "macos"))]
fn platform_register_callback() {}

#[cfg(not(target_os = "macos"))]
fn platform_check_status(_prompt_if_needed: bool) -> VoiceStatus {
    VoiceStatus {
        native_stt_supported: false,
        native_tts_supported: false,
        mic_permission: true,
        speech_permission: true,
        mic_status: "authorized".into(),
        speech_status: "authorized".into(),
        on_device_stt_available: false,
        platform: std::env::consts::OS.into(),
    }
}

#[cfg(not(target_os = "macos"))]
fn platform_open_settings(kind: Option<&str>) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    {
        let uri = if kind
            .map(|k| k.to_ascii_lowercase().contains("speech"))
            .unwrap_or(false)
        {
            "ms-settings:privacy-speech"
        } else {
            "ms-settings:privacy-microphone"
        };
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", uri])
            .spawn();
        return Ok(());
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = kind;
        Err("Open your system audio settings to enable microphone access.".into())
    }
}

#[cfg(not(target_os = "macos"))]
fn platform_start_listening(
    _lang: &str,
    _continuous: bool,
    _interrupt_tts: bool,
) -> Result<bool, String> {
    Err("Native OS speech capture is macOS-only; frontend Web Speech fallback should be used.".into())
}

#[cfg(not(target_os = "macos"))]
fn platform_stop_listening() {}

#[cfg(not(target_os = "macos"))]
fn platform_cancel_listening() {}

#[cfg(not(target_os = "macos"))]
fn platform_speak(_text: &str, _lang: &str, _interrupt: bool, _rate: f32, _epoch: u64) -> bool {
    false
}

#[cfg(not(target_os = "macos"))]
fn platform_stop_speaking(_for_barge_in: bool, _epoch: u64) {}

#[cfg(test)]
mod tests {
    use super::sanitize_text_for_speech;

    #[test]
    fn strips_markdown_citations_and_code_blocks_for_clean_tts() {
        let md = "### Next Step\n- Click **Appearance** in [System Settings](https://apple.com) [guide.pdf, p. 4].\n```bash\ndefaults write -g AppleInterfaceStyle Dark\n```";
        let spoken = sanitize_text_for_speech(md);
        assert!(spoken.contains("Next Step"));
        assert!(spoken.contains("Click Appearance in System Settings"));
        assert!(spoken.contains("See the code snippet in chat"));
        assert!(!spoken.contains("**"));
        assert!(!spoken.contains("https://"));
        assert!(!spoken.contains("guide.pdf"));
        assert!(!spoken.contains("defaults write"));
    }
}
