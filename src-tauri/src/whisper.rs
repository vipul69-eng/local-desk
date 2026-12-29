//! Local speech-to-text with Whisper.
//!
//! The microphone layer (`voice.rs` + `native/macos_voice.m`) cuts what it hears into utterances
//! and hands the audio to this module, which transcribes it with whisper.cpp. whisper.cpp is
//! compiled into the app itself (through the `whisper-rs` crate), so there is no separate
//! program to install and nothing listens on the network. Audio never leaves the process.
//!
//! The only thing fetched at run time is the model file: downloaded once, the first time voice
//! is used, from a pinned URL, and used only after its SHA-256 matches the value below.
//!
//! The engine is built for macOS only; other platforms keep using the WebView's recognizer.

use futures_util::StreamExt;
use serde::Serialize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};
use tokio::io::AsyncWriteExt;

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const PARTIAL_TIMEOUT_SECS: u64 = 15;
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const FINAL_TIMEOUT_SECS: u64 = 45;
const DOWNLOAD_STALL_SECS: u64 = 30;
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const SAMPLE_RATE: usize = 16_000;
/// whisper.cpp ignores input shorter than one second, so short commands ("stop") are padded.
const MIN_SAMPLES: usize = 17_600;

#[cfg_attr(target_os = "macos", allow(dead_code))]
pub const ENGINE_MISSING: &str =
    "Local speech recognition is available on macOS only in this version of Local Desk.";
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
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

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn worker_threads() -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    (cores / 2).clamp(2, 6)
}

/// Quiet recordings are raised towards full scale (by at most 6x), because Whisper is noticeably
/// less accurate on very quiet speech; anything under a second is padded with silence.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn prepare_audio(samples: &[f32]) -> Vec<f32> {
    let peak = samples.iter().fold(0.0f32, |acc, s| acc.max(s.abs()));
    let gain = if peak > 0.001 && peak < 0.5 {
        (0.9 / peak).min(6.0)
    } else {
        1.0
    };
    let mut out: Vec<f32> = samples
        .iter()
        .map(|s| (s * gain).clamp(-1.0, 1.0))
        .collect();
    if out.len() < MIN_SAMPLES {
        out.resize(MIN_SAMPLES, 0.0);
    }
    out
}

// ---------------- ENGINE (in-process whisper.cpp) ----------------

#[cfg(target_os = "macos")]
mod engine {
    use super::{
        language_code, model_dir, model_for, model_ready, prepare_audio, worker_threads,
        FINAL_TIMEOUT_SECS, MODEL_MISSING, PARTIAL_TIMEOUT_SECS, SAMPLE_RATE,
    };
    use std::os::raw::c_int;
    use std::sync::{Arc, Mutex as StdMutex, OnceLock};
    use std::time::{Duration, Instant};
    use tauri::AppHandle;
    use tokio::sync::Mutex as AsyncMutex;
    use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

    struct Loaded {
        ctx: Arc<WhisperContext>,
        model_file: &'static str,
    }

    /// A loaded model, ready to transcribe.
    #[derive(Clone)]
    pub struct Engine {
        ctx: Arc<WhisperContext>,
    }

    fn slot() -> &'static StdMutex<Option<Loaded>> {
        static SLOT: OnceLock<StdMutex<Option<Loaded>>> = OnceLock::new();
        SLOT.get_or_init(|| StdMutex::new(None))
    }

    fn loaded(model_file: &str) -> Option<Engine> {
        let guard = slot().lock().ok()?;
        let current = guard.as_ref()?;
        (current.model_file == model_file).then(|| Engine {
            ctx: current.ctx.clone(),
        })
    }

    /// Unloads the model and frees its memory. A transcription already running keeps its own
    /// reference and finishes first. Safe to call when nothing is loaded.
    pub fn stop_engine() {
        let taken = slot().lock().ok().and_then(|mut s| s.take());
        drop(taken);
    }

    fn load_context(path: &std::path::Path) -> Result<WhisperContext, String> {
        let mut gpu = WhisperContextParameters::default();
        gpu.use_gpu(true);
        match WhisperContext::new_with_params(path, gpu) {
            Ok(ctx) => Ok(ctx),
            Err(gpu_err) => {
                // Older Macs, or a GPU that cannot be used right now: the processor still works.
                let mut cpu = WhisperContextParameters::default();
                cpu.use_gpu(false);
                WhisperContext::new_with_params(path, cpu).map_err(|cpu_err| {
                    format!(
                        "Could not load the speech recognition model (GPU: {gpu_err:?}; CPU: {cpu_err:?})."
                    )
                })
            }
        }
    }

    /// Makes sure the model for `language` is loaded, loading it if needed.
    pub async fn ensure_engine(app: &AppHandle, language: &str) -> Result<Engine, String> {
        let model = model_for(language_code(language));

        static START_LOCK: OnceLock<AsyncMutex<()>> = OnceLock::new();
        let _starting = START_LOCK
            .get_or_init(|| AsyncMutex::new(()))
            .lock()
            .await;

        if let Some(engine) = loaded(model.file_name) {
            return Ok(engine);
        }
        if !model_ready(app, model).await {
            return Err(MODEL_MISSING.to_string());
        }
        let path = model_dir(app)?.join(model.file_name);
        let ctx = tokio::task::spawn_blocking(move || load_context(&path))
            .await
            .map_err(|e| format!("Speech model loader failed: {e}"))??;

        let ctx = Arc::new(ctx);
        if let Ok(mut guard) = slot().lock() {
            // Replaces (and frees) a model loaded for another language.
            *guard = Some(Loaded {
                ctx: ctx.clone(),
                model_file: model.file_name,
            });
        }
        Ok(Engine { ctx })
    }

    /// Transcribes 16 kHz mono audio. `partial` is the quick pass used for the live transcript
    /// while the user is still talking; the final pass spends more effort on accuracy.
    ///
    /// Errors never include what was said.
    pub async fn transcribe(
        engine: &Engine,
        samples: &[f32],
        code: &str,
        partial: bool,
    ) -> Result<String, String> {
        let ctx = engine.ctx.clone();
        let audio = prepare_audio(samples);
        let code = code.to_string();
        let limit = Duration::from_secs(if partial {
            PARTIAL_TIMEOUT_SECS
        } else {
            FINAL_TIMEOUT_SECS
        });

        tokio::task::spawn_blocking(move || -> Result<String, String> {
            let mut state = ctx
                .create_state()
                .map_err(|e| format!("Speech recognition could not start ({e:?})."))?;

            let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
            params.set_n_threads(worker_threads() as c_int);
            params.set_language(Some(code.as_str()));
            params.set_translate(false);
            params.set_no_context(true);
            params.set_no_timestamps(true);
            params.set_single_segment(partial);
            params.set_print_special(false);
            params.set_print_progress(false);
            params.set_print_realtime(false);
            params.set_print_timestamps(false);
            params.set_suppress_blank(true);
            params.set_suppress_nst(true);
            params.set_temperature(0.0);
            // On the final pass, let Whisper retry a doubtful segment at a higher temperature.
            params.set_temperature_inc(if partial { 0.0 } else { 0.2 });
            if partial {
                // Whisper always analyses a 30-second window. For the live transcript, only look
                // at roughly as much as was recorded, which is several times faster.
                let seconds = audio.len() as f64 / SAMPLE_RATE as f64;
                let audio_ctx = ((seconds * 50.0).ceil() as c_int + 96).min(1500);
                params.set_audio_ctx(audio_ctx);
            }
            // Give up on a pass that takes far too long instead of holding the queue.
            let deadline = Instant::now() + limit;
            let give_up: Box<dyn FnMut() -> bool> = Box::new(move || Instant::now() > deadline);
            params.set_abort_callback_safe::<Box<dyn FnMut() -> bool>, Box<dyn FnMut() -> bool>>(
                give_up,
            );

            state
                .full(params, &audio)
                .map_err(|e| format!("Speech recognition failed ({e:?})."))?;

            let mut text = String::new();
            for i in 0..state.full_n_segments() {
                if let Some(segment) = state.get_segment(i) {
                    if let Ok(piece) = segment.to_str_lossy() {
                        text.push_str(&piece);
                    }
                }
            }
            Ok(text.trim().to_string())
        })
        .await
        .map_err(|e| format!("Speech recognition worker failed: {e}"))?
    }
}

#[cfg(not(target_os = "macos"))]
mod engine {
    use super::ENGINE_MISSING;
    use tauri::AppHandle;

    #[derive(Clone)]
    pub struct Engine;

    pub fn stop_engine() {}

    #[allow(dead_code)]
    pub async fn ensure_engine(_app: &AppHandle, _language: &str) -> Result<Engine, String> {
        Err(ENGINE_MISSING.to_string())
    }

    #[allow(dead_code)]
    pub async fn transcribe(
        _engine: &Engine,
        _samples: &[f32],
        _code: &str,
        _partial: bool,
    ) -> Result<String, String> {
        Err(ENGINE_MISSING.to_string())
    }
}

#[allow(unused_imports)]
pub use engine::{ensure_engine, stop_engine, transcribe, Engine};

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
        engine_available: cfg!(target_os = "macos"),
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
