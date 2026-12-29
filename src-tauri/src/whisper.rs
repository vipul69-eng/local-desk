//! Local speech-to-text with Whisper.
//!
//! The microphone layer (`voice.rs` + `native/macos_voice.m`) cuts what it hears into utterances
//! and hands the audio to this module, which transcribes it with whisper.cpp's `whisper-server`
//! running as a child process on this machine. Audio is never sent anywhere else.
//!
//! Two things have to be on disk before this works:
//!   * the engine binary (`whisper-server`), shipped next to the app like `llama-server`;
//!   * a Whisper model file, downloaded once and checked against a pinned SHA-256.
//!
//! If either is missing the caller gets an error that says which one. There is deliberately no
//! silent fallback to the operating system's recognizer.

use futures_util::StreamExt;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex as StdMutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, Manager};
use tokio::io::AsyncWriteExt;
use tokio::sync::Mutex as AsyncMutex;

const PREFERRED_PORT: u16 = 38090;
const STARTUP_TIMEOUT_SECS: u64 = 45;
const PARTIAL_TIMEOUT_SECS: u64 = 15;
const FINAL_TIMEOUT_SECS: u64 = 45;
const DOWNLOAD_STALL_SECS: u64 = 30;
const SAMPLE_RATE: u32 = 16_000;
/// whisper.cpp refuses input shorter than one second, so short commands ("stop") are padded.
const MIN_SAMPLES: usize = 17_600;

pub const ENGINE_MISSING: &str = "Speech recognition engine is not installed. Add the whisper-server program to the app (see \"Speech recognition\" in the README), then try again.";
pub const MODEL_MISSING: &str = "The speech recognition model has not been downloaded yet.";

/// A Whisper model in whisper.cpp's format. The URL is pinned to one revision of the model
/// repository and the file is only used once its SHA-256 matches, so a changed or tampered
/// download is rejected.
pub struct WhisperModel {
    pub file_name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub bytes: u64,
}

/// English only. Noticeably more accurate for English than the multilingual model of the same size.
static MODEL_ENGLISH: WhisperModel = WhisperModel {
    file_name: "ggml-small.en-q5_1.bin",
    url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-small.en-q5_1.bin",
    sha256: "bfdff4894dcb76bbf647d56263ea2a96645423f1669176f4844a1bf8e478ad30",
    bytes: 190_098_681,
};

/// Used for every other language the app offers.
static MODEL_MULTILINGUAL: WhisperModel = WhisperModel {
    file_name: "ggml-small-q5_1.bin",
    url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-small-q5_1.bin",
    sha256: "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb",
    bytes: 190_085_487,
};

/// Maps the app's language names ("English", "Hindi", ...) to the codes Whisper expects.
/// Kept in step with `map_language_to_bcp47` in `native/macos_voice.m`.
pub fn language_code(language: &str) -> &'static str {
    let low = language.trim().to_lowercase();
    if low.contains("hin") || low.starts_with("hi") {
        "hi"
    } else if low.contains("spa") || low.contains("esp") || low.starts_with("es") {
        "es"
    } else if low.contains("fre") || low.contains("fra") || low.starts_with("fr") {
        "fr"
    } else if low.contains("ger") || low.contains("deu") || low.starts_with("de") {
        "de"
    } else {
        "en"
    }
}

pub fn model_for(code: &str) -> &'static WhisperModel {
    if code == "en" {
        &MODEL_ENGLISH
    } else {
        &MODEL_MULTILINGUAL
    }
}

fn model_dir(app: &AppHandle) -> Result<PathBuf, String> {
    Ok(crate::models_base_dir(app)?.join("whisper"))
}

fn as_model_file(model: &WhisperModel) -> crate::ModelFile {
    crate::ModelFile {
        name: model.file_name.to_string(),
        role: "speech".to_string(),
        url: model.url.to_string(),
        sha256: model.sha256.to_string(),
        bytes: model.bytes,
    }
}

/// True once the model file is on disk and its SHA-256 matches the pinned value.
pub async fn model_ready(app: &AppHandle, model: &WhisperModel) -> bool {
    let Ok(dir) = model_dir(app) else {
        return false;
    };
    crate::is_file_verified(&dir, &as_model_file(model)).await
}

// ---------------- ENGINE BINARY ----------------

fn target_triple() -> String {
    let arch = std::env::consts::ARCH;
    match std::env::consts::OS {
        "macos" => format!("{arch}-apple-darwin"),
        "windows" => format!("{arch}-pc-windows-msvc"),
        _ => format!("{arch}-unknown-linux-gnu"),
    }
}

/// Looks for `whisper-server` only in places the app itself controls: beside the app's own
/// executable (where a packaged build puts bundled programs) and, in development builds, in
/// `src-tauri/binaries/`. It never searches PATH or other install locations, so the app cannot
/// be made to run some other program that happens to carry the same name.
pub fn find_engine_binary() -> Option<PathBuf> {
    let suffix = std::env::consts::EXE_SUFFIX;
    let triple = target_triple();
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(format!("whisper-server{suffix}")));
            candidates.push(dir.join(format!("whisper-server-{triple}{suffix}")));
        }
    }

    if cfg!(debug_assertions) {
        candidates.push(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("binaries")
                .join(format!("whisper-server-{triple}{suffix}")),
        );
    }

    candidates.into_iter().find(|p| p.is_file())
}

// ---------------- ENGINE PROCESS ----------------

struct Engine {
    child: Child,
    port: u16,
    prefix: String,
    model_file: &'static str,
}

/// Where the running engine listens. `prefix` is a random path segment chosen at launch; see
/// `ensure_engine` for why.
#[derive(Clone)]
pub struct EngineAddr {
    port: u16,
    prefix: String,
}

fn engine_slot() -> &'static StdMutex<Option<Engine>> {
    static SLOT: OnceLock<StdMutex<Option<Engine>>> = OnceLock::new();
    SLOT.get_or_init(|| StdMutex::new(None))
}

/// Address of the engine if it is alive and has `model_file` loaded.
fn running_addr(model_file: &str) -> Option<EngineAddr> {
    let mut slot = engine_slot().lock().ok()?;
    let engine = slot.as_mut()?;
    match engine.child.try_wait() {
        Ok(None) if engine.model_file == model_file => Some(EngineAddr {
            port: engine.port,
            prefix: engine.prefix.clone(),
        }),
        _ => None,
    }
}

/// `Some(description)` if the engine process has ended.
fn exit_status_if_dead() -> Option<String> {
    let mut slot = engine_slot().lock().ok()?;
    let engine = slot.as_mut()?;
    match engine.child.try_wait() {
        Ok(Some(status)) => Some(status.to_string()),
        Ok(None) => None,
        Err(e) => Some(e.to_string()),
    }
}

fn store_engine(engine: Engine) {
    match engine_slot().lock() {
        Ok(mut slot) => {
            *slot = Some(engine);
        }
        Err(_) => {
            let mut orphan = engine;
            let _ = orphan.child.kill();
            let _ = orphan.child.wait();
        }
    }
}

/// Stops the engine and frees the model's memory. Safe to call when it is not running.
pub fn stop_engine() {
    let taken = engine_slot().lock().ok().and_then(|mut slot| slot.take());
    if let Some(mut engine) = taken {
        let _ = engine.child.kill();
        let _ = engine.child.wait();
    }
}

/// 32 hex characters that another program on this machine cannot guess.
fn random_token() -> String {
    let mut seed: Vec<u8> = Vec::with_capacity(64);

    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut source) = std::fs::File::open("/dev/urandom") {
            let mut buf = [0u8; 32];
            if source.read_exact(&mut buf).is_ok() {
                seed.extend_from_slice(&buf);
            }
        }
    }

    // Also mixed in so the value still varies if the system source could not be read.
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    seed.extend_from_slice(&nanos.to_le_bytes());
    seed.extend_from_slice(&std::process::id().to_le_bytes());

    let hex = format!("{:x}", Sha256::digest(&seed));
    hex.chars().take(32).collect()
}

fn worker_threads() -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    (cores / 2).clamp(2, 6)
}

fn spawn_engine(
    binary: &Path,
    model_path: &Path,
    port: u16,
    prefix: &str,
    code: &str,
) -> Result<Child, String> {
    let mut command = Command::new(binary);
    command
        .arg("-m")
        .arg(model_path)
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("--request-path")
        .arg(prefix)
        .arg("-t")
        .arg(worker_threads().to_string())
        .arg("-l")
        .arg(code)
        .arg("-nt")
        .arg("-sns")
        .stdin(Stdio::null())
        // The engine prints what it transcribed on standard output; never keep that.
        .stdout(Stdio::null())
        .stderr(if cfg!(debug_assertions) {
            Stdio::inherit()
        } else {
            Stdio::null()
        });

    command
        .spawn()
        .map_err(|e| format!("Could not start the speech recognition engine: {e}"))
}

/// Makes sure the engine is running with the model for `language`, starting it if needed, and
/// returns where to reach it.
pub async fn ensure_engine(app: &AppHandle, language: &str) -> Result<EngineAddr, String> {
    let code = language_code(language);
    let model = model_for(code);

    static START_LOCK: OnceLock<AsyncMutex<()>> = OnceLock::new();
    let _starting = START_LOCK
        .get_or_init(|| AsyncMutex::new(()))
        .lock()
        .await;

    if let Some(addr) = running_addr(model.file_name) {
        return Ok(addr);
    }
    // Not running, ended on its own, or loaded with the other language's model.
    stop_engine();

    let binary = find_engine_binary().ok_or_else(|| ENGINE_MISSING.to_string())?;
    if !model_ready(app, model).await {
        return Err(MODEL_MISSING.to_string());
    }
    let model_path = model_dir(app)?.join(model.file_name);
    let port = crate::pick_available_port(PREFERRED_PORT)?;

    // whisper-server answers any caller, allows any web origin, and has a route that loads a
    // model from an arbitrary path. It only listens on this machine, but a web page open in the
    // user's browser can still reach 127.0.0.1. Putting every route behind a random path chosen
    // at each launch means such a page cannot find them.
    let prefix = format!("/ld-{}", random_token());

    let child = spawn_engine(&binary, &model_path, port, &prefix, code)?;
    store_engine(Engine {
        child,
        port,
        prefix: prefix.clone(),
        model_file: model.file_name,
    });

    let http = app.state::<crate::AppState>().http.clone();
    let health_url = format!("http://127.0.0.1:{port}{prefix}/health");
    let deadline = Instant::now() + Duration::from_secs(STARTUP_TIMEOUT_SECS);

    loop {
        if let Some(status) = exit_status_if_dead() {
            stop_engine();
            return Err(format!(
                "The speech recognition engine stopped while starting ({status}). It may be the wrong build for this computer or too old; see \"Speech recognition\" in the README."
            ));
        }

        // 503 means "still loading the model". Any other answer means the server is up
        // (older engine versions have no health route and answer 404).
        let probe = http
            .get(&health_url)
            .timeout(Duration::from_secs(2))
            .send()
            .await;
        if let Ok(resp) = probe {
            if resp.status() != reqwest::StatusCode::SERVICE_UNAVAILABLE {
                break;
            }
        }

        if Instant::now() >= deadline {
            stop_engine();
            return Err("The speech recognition engine did not become ready in time.".to_string());
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }

    Ok(EngineAddr { port, prefix })
}

// ---------------- TRANSCRIPTION ----------------

/// 16 kHz, 16-bit, mono WAV. Quiet recordings are raised towards full scale first (by at most
/// 6x): Whisper is noticeably less accurate on very quiet speech.
fn encode_wav(samples: &[f32]) -> Vec<u8> {
    let peak = samples.iter().fold(0.0f32, |acc, s| acc.max(s.abs()));
    let gain = if peak > 0.001 && peak < 0.5 {
        (0.9 / peak).min(6.0)
    } else {
        1.0
    };

    let total = samples.len().max(MIN_SAMPLES);
    let data_len = (total * 2) as u32;
    let mut out: Vec<u8> = Vec::with_capacity(44 + total * 2);

    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // size of the format block
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // one channel
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes()); // bytes per second
    out.extend_from_slice(&2u16.to_le_bytes()); // bytes per sample frame
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());

    for sample in samples {
        let scaled = (sample * gain).clamp(-1.0, 1.0) * 32767.0;
        out.extend_from_slice(&(scaled as i16).to_le_bytes());
    }
    for _ in samples.len()..total {
        out.extend_from_slice(&0i16.to_le_bytes());
    }
    out
}

fn push_form_field(body: &mut Vec<u8>, boundary: &str, name: &str, value: &str) {
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
        )
        .as_bytes(),
    );
}

fn next_boundary() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("----LocalDeskSpeech{nanos:x}x{n:x}")
}

/// Transcribes 16 kHz mono audio. `partial` is the quick pass used for the live transcript
/// while the user is still talking; the final pass spends more effort on accuracy.
///
/// Errors never include what was said.
pub async fn transcribe(
    app: &AppHandle,
    addr: &EngineAddr,
    samples: &[f32],
    code: &str,
    partial: bool,
) -> Result<String, String> {
    let wav = encode_wav(samples);
    let boundary = next_boundary();

    let mut body: Vec<u8> = Vec::with_capacity(wav.len() + 1024);
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(&wav);
    body.extend_from_slice(b"\r\n");
    push_form_field(&mut body, &boundary, "response_format", "json");
    push_form_field(&mut body, &boundary, "language", code);
    push_form_field(&mut body, &boundary, "temperature", "0.0");
    // On the final pass, let Whisper retry a doubtful segment at a higher temperature.
    push_form_field(
        &mut body,
        &boundary,
        "temperature_inc",
        if partial { "0.0" } else { "0.2" },
    );
    if partial {
        // Whisper always analyses a 30-second window. For the live transcript, only look at
        // roughly as much as was actually recorded, which is several times faster.
        let seconds = samples.len().max(MIN_SAMPLES) as f64 / SAMPLE_RATE as f64;
        let audio_ctx = ((seconds * 50.0).ceil() as u32 + 96).min(1500);
        push_form_field(&mut body, &boundary, "audio_ctx", &audio_ctx.to_string());
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());

    let http = app.state::<crate::AppState>().http.clone();
    let url = format!("http://127.0.0.1:{}{}/inference", addr.port, addr.prefix);
    let timeout_secs = if partial {
        PARTIAL_TIMEOUT_SECS
    } else {
        FINAL_TIMEOUT_SECS
    };

    let resp = http
        .post(&url)
        .header(
            reqwest::header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(body)
        .timeout(Duration::from_secs(timeout_secs))
        .send()
        .await
        .map_err(|e| format!("The speech recognition engine did not answer: {e}"))?;

    let status = resp.status();
    let raw = resp
        .text()
        .await
        .map_err(|e| format!("The speech recognition engine answer was cut off: {e}"))?;
    if !status.is_success() {
        return Err(format!("Speech recognition engine error (HTTP {status})."));
    }

    let value: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|_| "The speech recognition engine sent an unreadable answer.".to_string())?;
    if value.get("error").is_some() {
        return Err("The speech recognition engine could not process the audio.".to_string());
    }
    Ok(value
        .get("text")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string())
}

// ---------------- SETUP STATUS & MODEL DOWNLOAD ----------------

pub struct SetupStatus {
    pub engine_available: bool,
    pub model_ready: bool,
    pub model_name: String,
    pub model_bytes: u64,
}

pub async fn setup_status(app: &AppHandle, language: &str) -> SetupStatus {
    let model = model_for(language_code(language));
    SetupStatus {
        engine_available: find_engine_binary().is_some(),
        model_ready: model_ready(app, model).await,
        model_name: model.file_name.to_string(),
        model_bytes: model.bytes,
    }
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SpeechModelProgressPayload {
    pub downloaded: u64,
    pub total: u64,
    /// "downloading" | "verifying" | "ready" | "cancelled" | "error"
    pub status: String,
    pub message: Option<String>,
}

static DOWNLOAD_BUSY: AtomicBool = AtomicBool::new(false);
static DOWNLOAD_CANCEL: AtomicBool = AtomicBool::new(false);

struct DownloadBusyGuard;
impl Drop for DownloadBusyGuard {
    fn drop(&mut self) {
        DOWNLOAD_BUSY.store(false, Ordering::SeqCst);
    }
}

fn emit_progress(app: &AppHandle, downloaded: u64, total: u64, status: &str, message: Option<String>) {
    let _ = app.emit(
        "speech-model-progress",
        SpeechModelProgressPayload {
            downloaded,
            total,
            status: status.to_string(),
            message,
        },
    );
}

async fn fetch_model(app: &AppHandle, model: &WhisperModel) -> Result<(), String> {
    let dir = model_dir(app)?;
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|e| format!("Could not create the speech model folder: {e}"))?;

    let final_path = dir.join(model.file_name);
    let part_path = dir.join(format!("{}.part", model.file_name));
    let stamp_path = dir.join(format!("{}.verified", model.file_name));

    let http = app.state::<crate::AppState>().http.clone();
    let resp = http
        .get(model.url)
        .send()
        .await
        .map_err(|e| format!("Network connection error: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Download server returned HTTP {}", resp.status()));
    }

    let mut file = tokio::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&part_path)
        .await
        .map_err(|e| format!("Cannot write the speech model to disk: {e}"))?;

    let mut stream = resp.bytes_stream();
    let mut downloaded = 0u64;
    let mut last_emit = Instant::now();

    loop {
        if DOWNLOAD_CANCEL.load(Ordering::SeqCst) {
            drop(file);
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err("Download cancelled.".to_string());
        }

        let next = tokio::time::timeout(Duration::from_secs(DOWNLOAD_STALL_SECS), stream.next())
            .await
            .map_err(|_| "Connection stalled. Check your network and try again.".to_string())?;
        let Some(chunk_res) = next else {
            break;
        };
        let chunk = chunk_res.map_err(|e| format!("Download interrupted: {e}"))?;

        file.write_all(&chunk)
            .await
            .map_err(|e| format!("Disk write error (check available storage space): {e}"))?;
        downloaded += chunk.len() as u64;

        if downloaded > model.bytes {
            drop(file);
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err("The download was larger than the expected speech model and was discarded.".to_string());
        }

        if last_emit.elapsed() >= Duration::from_millis(200) {
            emit_progress(app, downloaded, model.bytes, "downloading", None);
            last_emit = Instant::now();
        }
    }

    file.flush()
        .await
        .map_err(|e| format!("Failed saving the speech model: {e}"))?;
    drop(file);

    emit_progress(app, downloaded, model.bytes, "verifying", None);

    // The checksum is the gate. The size check only avoids hashing an obviously short file.
    let checksum_ok = downloaded == model.bytes
        && crate::sha256_file_streaming(&part_path, Some(&DOWNLOAD_CANCEL))
            .await
            .map(|actual| actual == model.sha256)
            .unwrap_or(false);
    if !checksum_ok {
        let _ = tokio::fs::remove_file(&part_path).await;
        return Err(
            "The downloaded speech model was incomplete or did not match its expected checksum, and was discarded. Please try again."
                .to_string(),
        );
    }

    tokio::fs::rename(&part_path, &final_path)
        .await
        .map_err(|e| format!("Could not finalize the speech model: {e}"))?;
    // Same stamp format `is_file_verified` reads, so the file is not hashed again on every check.
    let _ = tokio::fs::write(&stamp_path, format!("{}:{}", model.sha256, model.bytes)).await;
    Ok(())
}

/// Downloads the Whisper model for `language` (about 190 MB, once). Progress is reported on the
/// `speech-model-progress` event.
#[tauri::command]
pub async fn download_speech_model(app: AppHandle, language: Option<String>) -> Result<(), String> {
    let lang = language.unwrap_or_else(|| "English".to_string());
    let model = model_for(language_code(&lang));

    if model_ready(&app, model).await {
        emit_progress(&app, model.bytes, model.bytes, "ready", None);
        return Ok(());
    }

    if DOWNLOAD_BUSY
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err("The speech model is already downloading.".to_string());
    }
    let _busy = DownloadBusyGuard;
    DOWNLOAD_CANCEL.store(false, Ordering::SeqCst);

    emit_progress(&app, 0, model.bytes, "downloading", None);
    let result = fetch_model(&app, model).await;
    match &result {
        Ok(()) => emit_progress(&app, model.bytes, model.bytes, "ready", None),
        Err(message) => {
            let status = if DOWNLOAD_CANCEL.load(Ordering::SeqCst) {
                "cancelled"
            } else {
                "error"
            };
            emit_progress(&app, 0, model.bytes, status, Some(message.clone()));
        }
    }
    result
}

#[tauri::command]
pub async fn cancel_speech_model_download() -> Result<(), String> {
    DOWNLOAD_CANCEL.store(true, Ordering::SeqCst);
    Ok(())
}
