use serde::Serialize;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;
use tauri::{AppHandle, Emitter};

/// How long the Whisper model stays in memory after voice is switched off.
const WHISPER_IDLE_STOP_SECS: u64 = 120;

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
    /// Who turns speech into text: "whisper" (a local model), "system" (the operating
    /// system's recognizer) or "browser" (the WebView's).
    pub stt_engine: String,
    /// Only meaningful when `stt_engine` is "whisper".
    pub whisper_engine_available: bool,
    pub whisper_model_ready: bool,
    pub whisper_model_name: String,
    pub whisper_model_bytes: u64,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct VoiceTranscriptPayload {
    pub window_label: String,
    pub text: String,
    pub is_final: bool,
    /// "whisper" or "system".
    pub engine: String,
    /// Whisper only: the assistant was speaking while this was recorded, so it may be (or
    /// contain) the assistant's own voice. The app decides from the words.
    pub during_tts: bool,
    /// Whisper only: the user had already been recognised as interrupting.
    pub user_unlocked: bool,
    /// Whisper only: recorded through the echo-cancelling microphone path.
    pub echo_cancelled: bool,
    /// Whisper only: how much of the recording was actual sound, in milliseconds.
    pub voiced_ms: u32,
}

impl VoiceTranscriptPayload {
    /// A transcript from the operating system's recognizer, which does its own echo handling.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    fn from_system(window_label: String, text: String, is_final: bool) -> Self {
        Self {
            window_label,
            text,
            is_final,
            engine: "system".into(),
            during_tts: false,
            user_unlocked: false,
            echo_cancelled: false,
            voiced_ms: 0,
        }
    }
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
    stt_language: String,
}

static APP_HANDLE_CELL: OnceLock<AppHandle> = OnceLock::new();
static ROUTING_STATE: OnceLock<Mutex<VoiceRoutingState>> = OnceLock::new();

fn routing_lock() -> &'static Mutex<VoiceRoutingState> {
    ROUTING_STATE.get_or_init(|| {
        Mutex::new(VoiceRoutingState {
            stt_window: "main".into(),
            tts_window: "main".into(),
            stt_language: "English".into(),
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
        note_listening_stopped();
    }
    if stop_tts {
        platform_stop_speaking(false, 0);
    }
}

pub fn stop_all_voice_sync() {
    platform_cancel_listening();
    note_listening_stopped();
    platform_stop_speaking(false, 0);
}

// ---------------- WHISPER SPEECH-TO-TEXT ----------------
//
// With Whisper selected, the native layer only records: it cuts the microphone signal into
// utterances and passes the audio here. This section transcribes it with Whisper, which is
// built into the app (`whisper.rs`), and emits the same `voice-transcript` events the system recognizer does.

/// Whisper is the speech-to-text engine on macOS. The operating system's recognizer is used
/// only if a developer asks for it explicitly with `LOCAL_DESK_STT_ENGINE=system`; the app never
/// falls back to it on its own.
pub(crate) fn whisper_selected() -> bool {
    cfg!(target_os = "macos")
        && !matches!(
            std::env::var("LOCAL_DESK_STT_ENGINE").as_deref(),
            Ok("system")
        )
}

/// One piece of recorded speech handed over by the native microphone layer.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) struct CapturedAudio {
    /// `false`: a snapshot of an utterance still being spoken, for the live transcript.
    pub is_final: bool,
    /// 16 kHz mono. Empty on a final means the utterance turned out to be only noise.
    pub samples: Vec<f32>,
    pub utterance_id: u64,
    pub touched_tts: bool,
    pub user_unlocked: bool,
    pub echo_cancelled: bool,
    pub voiced_ms: u32,
}

/// Bumped whenever listening stops, so results still in flight from before are dropped.
static LISTEN_GEN: AtomicU64 = AtomicU64::new(0);
static STT_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Highest utterance already finished; late live-transcript results for it are dropped.
static LAST_FINAL_UTTERANCE: AtomicU64 = AtomicU64::new(0);
/// Only one live-transcript pass runs at a time; snapshots arriving meanwhile are skipped.
static PARTIAL_BUSY: AtomicBool = AtomicBool::new(false);

struct PartialSlotGuard;
impl Drop for PartialSlotGuard {
    fn drop(&mut self) {
        PARTIAL_BUSY.store(false, Ordering::SeqCst);
    }
}

fn final_order_lock() -> &'static tokio::sync::Mutex<()> {
    static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

fn current_stt_language() -> String {
    routing_lock()
        .lock()
        .map(|s| s.stt_language.clone())
        .unwrap_or_else(|_| "English".into())
}

/// Call whenever the microphone is switched off. Drops results still in flight and unloads the
/// Whisper engine if voice stays off for a while.
fn note_listening_stopped() {
    // A half-heard utterance doesn't carry its window over to the next listening session.
    let _ = system_utterance_window(true);
    utterance_windows()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clear();
    if !STT_ACTIVE.swap(false, Ordering::SeqCst) {
        return;
    }
    let stopped_gen = LISTEN_GEN.fetch_add(1, Ordering::SeqCst) + 1;
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(Duration::from_secs(WHISPER_IDLE_STOP_SECS)).await;
        if !STT_ACTIVE.load(Ordering::SeqCst) && LISTEN_GEN.load(Ordering::SeqCst) == stopped_gen {
            crate::whisper::stop_engine();
        }
    });
}

/// The window that owned the microphone when each Whisper utterance began. A transcript goes
/// there even if another window takes voice over while it is still being transcribed.
fn utterance_windows() -> &'static Mutex<HashMap<u64, String>> {
    static MAP: OnceLock<Mutex<HashMap<u64, String>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Records (first call) or returns the window an utterance belongs to. `finished` forgets it.
fn utterance_window(utterance_id: u64, finished: bool) -> String {
    let mut map = utterance_windows()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let window = map
        .entry(utterance_id)
        .or_insert_with(active_stt_window)
        .clone();
    if finished {
        map.remove(&utterance_id);
        // Utterances whose final never came (listening stopped) are not kept forever.
        map.retain(|id, _| *id > utterance_id.saturating_sub(32));
    }
    window
}

/// Same for the system recognizer, which reports one utterance at a time.
fn system_utterance_window(finished: bool) -> String {
    static CURRENT: Mutex<Option<String>> = Mutex::new(None);
    let mut slot = CURRENT.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let window = slot.get_or_insert_with(active_stt_window).clone();
    if finished {
        *slot = None;
    }
    window
}

fn emit_whisper_transcript(app: &AppHandle, audio: &CapturedAudio, text: String) {
    let _ = app.emit(
        "voice-transcript",
        VoiceTranscriptPayload {
            window_label: utterance_window(audio.utterance_id, audio.is_final),
            text,
            is_final: audio.is_final,
            engine: "whisper".into(),
            during_tts: audio.touched_tts,
            user_unlocked: audio.user_unlocked,
            echo_cancelled: audio.echo_cancelled,
            voiced_ms: audio.voiced_ms,
        },
    );
}

/// Entry point for audio from the native microphone layer. Returns immediately; transcription
/// runs in the background.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn submit_captured_audio(audio: CapturedAudio) {
    let Some(app) = APP_HANDLE_CELL.get().cloned() else {
        return;
    };
    if !STT_ACTIVE.load(Ordering::SeqCst) {
        return;
    }
    let listen_gen = LISTEN_GEN.load(Ordering::SeqCst);

    if audio.is_final {
        LAST_FINAL_UTTERANCE.fetch_max(audio.utterance_id, Ordering::SeqCst);
        // Pin the window now, before transcription, in case voice moves meanwhile.
        let _ = utterance_window(audio.utterance_id, false);
        tauri::async_runtime::spawn(async move {
            transcribe_final(app, audio, listen_gen).await;
        });
        return;
    }

    if PARTIAL_BUSY.swap(true, Ordering::SeqCst) {
        let _ = utterance_window(audio.utterance_id, false);
        return;
    }
    let _ = utterance_window(audio.utterance_id, false);
    tauri::async_runtime::spawn(async move {
        let _slot = PartialSlotGuard;
        transcribe_partial(app, audio, listen_gen).await;
    });
}

async fn transcribe_partial(app: AppHandle, audio: CapturedAudio, listen_gen: u64) {
    let language = current_stt_language();
    let code = crate::whisper::language_code(&language);

    let Ok(engine) = crate::whisper::ensure_engine(&app, &language).await else {
        return;
    };
    let Ok(text) = crate::whisper::transcribe(&engine, &audio.samples, code, true).await else {
        return;
    };

    let stale = LISTEN_GEN.load(Ordering::SeqCst) != listen_gen
        || LAST_FINAL_UTTERANCE.load(Ordering::SeqCst) >= audio.utterance_id;
    if stale || text.is_empty() {
        return;
    }
    emit_whisper_transcript(&app, &audio, text);
}

async fn transcribe_final(app: AppHandle, audio: CapturedAudio, listen_gen: u64) {
    // Utterances are answered in the order they were spoken.
    let _in_order = final_order_lock().lock().await;
    if LISTEN_GEN.load(Ordering::SeqCst) != listen_gen {
        return;
    }
    if audio.samples.is_empty() {
        // Only noise: an empty final clears any live transcript already on screen.
        emit_whisper_transcript(&app, &audio, String::new());
        return;
    }

    let language = current_stt_language();
    let code = crate::whisper::language_code(&language);

    let mut outcome: Result<String, String> =
        Err("The speech recognition model is not loaded.".to_string());
    for attempt in 0..2 {
        outcome = match crate::whisper::ensure_engine(&app, &language).await {
            Ok(engine) => crate::whisper::transcribe(&engine, &audio.samples, code, false).await,
            Err(e) => Err(e),
        };
        if outcome.is_ok() {
            break;
        }
        if attempt == 0 {
            // Reload the model and try once more.
            crate::whisper::stop_engine();
        }
    }

    if LISTEN_GEN.load(Ordering::SeqCst) != listen_gen {
        return;
    }
    match outcome {
        Ok(text) => emit_whisper_transcript(&app, &audio, text),
        Err(message) => {
            emit_whisper_transcript(&app, &audio, String::new());
            // Nothing can be transcribed, so do not leave a microphone open that goes nowhere.
            platform_cancel_listening();
            note_listening_stopped();
            let _ = app.emit(
                "voice-error",
                VoiceErrorPayload {
                    window_label: active_stt_window(),
                    message,
                },
            );
        }
    }
}

fn strip_tagged_blocks(input: &str, open_tag: &str, close_tag: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find(open_tag) {
        out.push_str(&rest[..start]);
        let after = &rest[start + open_tag.len()..];
        if let Some(end) = after.find(close_tag) {
            rest = &after[end + close_tag.len()..];
        } else {
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out
}

/// Removes balanced `{ ... }` JSON object payloads containing `"key":` pairs so raw tool JSON is never spoken.
fn strip_raw_json_objects(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;

    while i < chars.len() {
        if chars[i] == '{' {
            let mut depth = 0usize;
            let mut in_str = false;
            let mut esc = false;
            let mut end_idx = None;

            for j in i..chars.len() {
                let c = chars[j];
                if in_str {
                    if esc {
                        esc = false;
                    } else if c == '\\' {
                        esc = true;
                    } else if c == '"' {
                        in_str = false;
                    }
                    continue;
                }
                if c == '"' {
                    in_str = true;
                } else if c == '{' {
                    depth += 1;
                } else if c == '}' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        end_idx = Some(j);
                        break;
                    }
                }
            }

            if let Some(close) = end_idx {
                let candidate: String = chars[i..=close].iter().collect();
                if candidate.contains("\":") {
                    i = close + 1;
                    continue;
                }
            } else {
                // Unclosed streaming JSON payload like `{"needs_confirmation":`
                let tail: String = chars[i..].iter().collect();
                if tail.contains("\":") {
                    break;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }

    out
}

fn looks_like_inline_shell_command(span: &str) -> bool {
    let trimmed = span.trim();
    if !trimmed.contains(' ') {
        return false;
    }
    if trimmed.contains(" | ")
        || trimmed.contains(" && ")
        || trimmed.contains(" 2>")
        || trimmed.contains(" --")
        || trimmed.contains(" -")
    {
        return true;
    }
    let first = trimmed.split_whitespace().next().unwrap_or("");
    matches!(
        first,
        "ls" | "cd"
            | "mv"
            | "cp"
            | "rm"
            | "mkdir"
            | "find"
            | "fd"
            | "rg"
            | "grep"
            | "mdfind"
            | "stat"
            | "du"
            | "df"
            | "ps"
            | "lsof"
            | "scutil"
            | "defaults"
            | "brew"
            | "system_profiler"
            | "git"
            | "open"
            | "chmod"
            | "chown"
            | "sudo"
            | "curl"
            | "wget"
    )
}

/// Words that should not be read out as written: email addresses and long digit runs (IDs, card
/// or phone numbers) point to the chat instead. Keeps trailing punctuation.
fn speakable_replacement(word: &str) -> Option<String> {
    let core = word.trim_matches(|c: char| matches!(c, '(' | ')' | '"' | '\'' | ',' | '.' | ';' | ':' | '!' | '?' | '<' | '>'));
    if core.is_empty() {
        return None;
    }
    let tail: String = word
        .chars()
        .rev()
        .take_while(|c| matches!(c, '.' | ',' | ';' | ':' | '!' | '?'))
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    if let Some((user, domain)) = core.split_once('@') {
        if !user.is_empty() && domain.contains('.') && !domain.starts_with('.') {
            return Some(format!("the email address in chat{tail}"));
        }
    }
    if core.len() >= 9 && core.chars().all(|c| c.is_ascii_digit()) {
        return Some(format!("the number shown in chat{tail}"));
    }
    None
}

fn collapse_filesystem_token(word: &str) -> Option<String> {
    let trimmed_start = word.trim_start_matches(['(', '"', '\'']);
    let prefix_len = word.len() - trimmed_start.len();
    let core = trimmed_start.trim_end_matches([')', '.', ',', ';', ':', '!', '?', '"', '\'']);
    let suffix = &trimmed_start[core.len()..];

    let is_unix_path = (core.starts_with("/Users/")
        || core.starts_with("/System/")
        || core.starts_with("/Applications/")
        || core.starts_with("/Volumes/")
        || core.starts_with("/var/")
        || core.starts_with("/tmp/")
        || core.starts_with("/opt/")
        || core.starts_with("/etc/")
        || core.starts_with("~/"))
        && core.matches('/').count() >= 2;

    let bytes = core.as_bytes();
    let is_win_path = bytes.len() >= 4
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && bytes[2] == b'\\'
        && core.matches('\\').count() >= 2;
    // `\\server\share\file`
    let is_unc_path = core.starts_with("\\\\") && core.matches('\\').count() >= 4;

    if !is_unix_path && !is_win_path && !is_unc_path {
        return None;
    }

    let base = core
        .trim_end_matches(['/', '\\'])
        .rsplit(['/', '\\'])
        .next()
        .filter(|s| !s.is_empty())?;
    Some(format!("{}{}{}", &word[..prefix_len], base, suffix))
}

fn sanitize_inline_backticks(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;

    while let Some(open) = rest.find('`') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        if let Some(close) = after.find('`') {
            let inner = after[..close].trim();
            if let Some(short_path) = collapse_filesystem_token(inner) {
                out.push_str(&short_path);
            } else if looks_like_inline_shell_command(inner) {
                // Omit raw shell commands and flags from spoken audio
                out.push(' ');
            } else {
                out.push_str(inner);
            }
            rest = &after[close + 1..];
        } else {
            // Unclosed streaming backtick
            let tail = after.trim();
            if !looks_like_inline_shell_command(tail) && collapse_filesystem_token(tail).is_none() {
                out.push_str(after);
            }
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out
}

fn is_raw_cli_dump_line(trimmed: &str) -> bool {
    if let Some(cmd) = trimmed
        .strip_prefix("$ ")
        .or_else(|| trimmed.strip_prefix("% "))
    {
        if looks_like_inline_shell_command(cmd) {
            return true;
        }
    }
    let upper = trimmed.to_ascii_uppercase();
    (upper.starts_with("PID ") && upper.contains("%CPU"))
        || (upper.starts_with("FILESYSTEM ") && upper.contains("MOUNTED ON"))
        || (upper.starts_with("TOTAL ") && trimmed.split_whitespace().count() == 2)
}

/// Strips Markdown syntax, citations, URLs, raw JSON payloads, shell commands, and full paths so spoken TTS reads cleanly.
pub fn sanitize_text_for_speech(raw: &str) -> String {
    if raw.trim().is_empty() {
        return String::new();
    }

    let without_tags = strip_tagged_blocks(
        &strip_tagged_blocks(raw, "<|tool_call>", "<tool_call|>"),
        "<|channel>",
        "<channel|>",
    );

    let mut without_fences = String::with_capacity(without_tags.len());
    let mut rest = without_tags.as_str();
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

    let without_json = strip_raw_json_objects(&without_fences);
    let without_inline_cmds = sanitize_inline_backticks(&without_json);

    let mut link_cleaned = String::with_capacity(without_inline_cmds.len());
    let chars: Vec<char> = without_inline_cmds.chars().collect();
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
    let mut table_mentioned = false;
    for line in link_cleaned.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || is_raw_cli_dump_line(trimmed) {
            continue;
        }
        // A Markdown table row: read once as a pointer to the chat, never cell by cell.
        if trimmed.starts_with('|') && trimmed.ends_with('|') && trimmed.matches('|').count() >= 3 {
            if !table_mentioned {
                cleaned_lines.push("See the table in chat".to_string());
                table_mentioned = true;
            }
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

        let mut spoken_tokens: Vec<String> = Vec::new();
        for raw_word in stripped_bullet.split_whitespace() {
            if raw_word.starts_with("http://") || raw_word.starts_with("https://") {
                continue;
            }
            if let Some(spoken) = speakable_replacement(raw_word) {
                spoken_tokens.push(spoken);
                continue;
            }
            let path_shortened =
                collapse_filesystem_token(raw_word).unwrap_or_else(|| raw_word.to_string());
            let cleaned_word: String = path_shortened
                .chars()
                .map(|c| match c {
                    '*' | '_' | '`' | '~' => ' ',
                    '|' => ',',
                    _ => c,
                })
                .collect();
            for sub in cleaned_word.split_whitespace() {
                spoken_tokens.push(sub.to_string());
            }
        }

        if !spoken_tokens.is_empty() {
            cleaned_lines.push(spoken_tokens.join(" "));
        }
    }

    cleaned_lines.join(". ").replace("..", ".").trim().to_string()
}

// ---------------- TAURI COMMANDS ----------------

#[tauri::command]
pub async fn check_voice_status(
    app: AppHandle,
    prompt: Option<bool>,
    language: Option<String>,
) -> Result<VoiceStatus, String> {
    init_voice_bridge(&app);
    let prompt_if_needed = prompt.unwrap_or(false);
    let mut status = tokio::task::spawn_blocking(move || platform_check_status(prompt_if_needed))
        .await
        .map_err(|e| format!("Voice status check failed: {e}"))?;

    if whisper_selected() {
        let lang = language.unwrap_or_else(|| "English".into());
        let setup = crate::whisper::setup_status(&app, &lang).await;
        status.stt_engine = "whisper".into();
        status.whisper_engine_available = setup.engine_available;
        status.whisper_model_ready = setup.model_ready;
        status.whisper_model_name = setup.model_name;
        status.whisper_model_bytes = setup.model_bytes;
    }
    Ok(status)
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
    let lang = language.unwrap_or_else(|| "English".into());
    if let Ok(mut route) = routing_lock().lock() {
        route.stt_window = window_label;
        route.stt_language = lang.clone();
    }
    let is_continuous = continuous.unwrap_or(true);
    let should_interrupt = interrupt_tts.unwrap_or(false);

    let use_whisper = whisper_selected();
    if use_whisper {
        // Load the model before the microphone opens. If the engine or the model is missing
        // this fails here, with a message the user can act on, instead of recording audio
        // that nothing can transcribe.
        crate::whisper::ensure_engine(&app, &lang).await?;
        STT_ACTIVE.store(true, Ordering::SeqCst);
    }

    let started = tokio::task::spawn_blocking(move || {
        platform_start_listening(&lang, is_continuous, should_interrupt)
    })
    .await
    .map_err(|e| format!("Voice listener worker failed: {e}"))?;

    if use_whisper && started.is_err() {
        note_listening_stopped();
    }
    started
}

#[tauri::command]
pub async fn stop_voice_listening() -> Result<(), String> {
    tokio::task::spawn_blocking(platform_stop_listening)
        .await
        .map_err(|e| format!("Failed stopping voice listener: {e}"))
}

#[tauri::command]
pub async fn cancel_voice_listening() -> Result<(), String> {
    let result = tokio::task::spawn_blocking(platform_cancel_listening)
        .await
        .map_err(|e| format!("Failed cancelling voice listener: {e}"));
    note_listening_stopped();
    result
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
    // Nothing to say: false, so no window marks the app as speaking for audio that never
    // plays (no TTS start or end event would ever come to clear that).
    if cleaned.is_empty() {
        return Ok(false);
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
    /// (kind, samples, sample_count, utterance_id, flags, voiced_ms) — see `macos_voice.m`.
    type MacVoiceAudioCb = extern "C" fn(c_int, *const f32, u32, u64, c_int, u32);

    extern "C" {
        fn macos_voice_set_callback(cb: MacVoiceEventCb);
        fn macos_voice_set_audio_callback(cb: MacVoiceAudioCb);
        fn macos_voice_set_engine(engine: c_int);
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
                let win = super::system_utterance_window(false);
                let _ = app.emit(
                    "voice-transcript",
                    VoiceTranscriptPayload::from_system(win, text, false),
                );
            }
            2 => {
                let win = super::system_utterance_window(true);
                let _ = app.emit(
                    "voice-transcript",
                    VoiceTranscriptPayload::from_system(win, text, true),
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

    /// Receives recorded speech from the native layer while Whisper is the engine. `samples`
    /// is only valid during this call, so it is copied before anything else happens.
    extern "C" fn handle_macos_voice_audio(
        kind: c_int,
        samples: *const f32,
        sample_count: u32,
        utterance_id: u64,
        flags: c_int,
        voiced_ms: u32,
    ) {
        let pcm: Vec<f32> = if samples.is_null() || sample_count == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(samples, sample_count as usize).to_vec() }
        };
        super::submit_captured_audio(super::CapturedAudio {
            is_final: kind == 2,
            samples: pcm,
            utterance_id,
            touched_tts: flags & 1 != 0,
            user_unlocked: flags & 2 != 0,
            echo_cancelled: flags & 4 != 0,
            voiced_ms,
        });
    }

    pub fn register_callback() {
        REGISTER_CB_ONCE.call_once(|| unsafe {
            macos_voice_set_callback(handle_macos_voice_event);
            macos_voice_set_audio_callback(handle_macos_voice_audio);
            macos_voice_set_engine(if super::whisper_selected() { 1 } else { 0 });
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
            stt_engine: "system".into(),
            whisper_engine_available: false,
            whisper_model_ready: false,
            whisper_model_name: String::new(),
            whisper_model_bytes: 0,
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
        stt_engine: "browser".into(),
        whisper_engine_available: false,
        whisper_model_ready: false,
        whisper_model_name: String::new(),
        whisper_model_bytes: 0,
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
    fn utterance_stays_with_the_window_it_started_in() {
        let set_owner = |w: &str| super::routing_lock().lock().unwrap().stt_window = w.into();
        set_owner("main");
        let id = 9_000_001;
        assert_eq!(super::utterance_window(id, false), "main");
        set_owner("quick-bar");
        assert_eq!(super::utterance_window(id, false), "main");
        assert_eq!(super::utterance_window(id, true), "main");
        // A new utterance goes to the new owner.
        assert_eq!(super::utterance_window(id + 1, true), "quick-bar");
        set_owner("main");
    }

    #[test]
    fn speech_points_to_chat_for_emails_numbers_tables_and_network_paths() {
        let spoken = sanitize_text_for_speech(
            "Mail ann.lee@example.com, ref 123456789012.\n| Name | Size |\n|---|---|\n| a | 1 |\nOpen \\\\server\\share\\team\\plan.docx",
        );
        assert!(!spoken.contains('@'), "{spoken}");
        assert!(spoken.contains("email address in chat"), "{spoken}");
        assert!(!spoken.contains("123456789"), "{spoken}");
        assert_eq!(spoken.matches("See the table in chat").count(), 1, "{spoken}");
        assert!(!spoken.contains("Size"), "{spoken}");
        assert!(spoken.contains("plan.docx") && !spoken.contains("server"), "{spoken}");
        assert!(sanitize_text_for_speech("It costs 1,250 dollars").contains("1,250"));
    }

    #[test]
    fn unclosed_code_fence_is_never_read_out() {
        let spoken = sanitize_text_for_speech("Run this:\n```bash\nrm -rf ~/tmp");
        assert!(!spoken.contains("rm"), "{spoken}");
    }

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
    #[test]
    fn strips_raw_json_shell_commands_and_full_paths_from_tts() {
        let raw = "Found `/Users/alice/Downloads/tax_invoice.pdf`.\n{\"needs_confirmation\": true, \"command\": \"mv ~/Downloads/a.txt ~/Desktop\"}\nRun `find ~/Downloads -name \"*.pdf\" 2>/dev/null` or check /Users/alice/Desktop/notes.txt.";
        let spoken = sanitize_text_for_speech(raw);
        assert!(spoken.contains("tax invoice.pdf"));
        assert!(spoken.contains("notes.txt"));
        assert!(!spoken.contains("/Users/alice"));
        assert!(!spoken.contains("needs_confirmation"));
        assert!(!spoken.contains("2>/dev/null"));
    }
}
