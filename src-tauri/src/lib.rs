mod accessibility;
mod ocr;
mod rag;
mod screen;
mod screen_tools;
mod threads;
mod tools;
mod voice;
mod whisper;

use base64::Engine as _;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};
use tauri::{
    AppHandle, Emitter, Manager, PhysicalPosition, Position, State, WebviewUrl, WebviewWindow,
    WebviewWindowBuilder, WindowEvent,
};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;
use tokio::fs::{self, OpenOptions};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::{Mutex as AsyncMutex, RwLock};

const REMOTE_MANIFEST_URL: Option<&str> = None;
const PREFERRED_PORT: u16 = 38080;
const PREFERRED_EMBED_PORT: u16 = 38081;
const IDLE_UNLOAD_SECS: u64 = 180;
const EMBED_IDLE_UNLOAD_SECS: u64 = 90;
const CHUNK_TIMEOUT_SECS: u64 = 30;
const MAX_TOOL_ROUNDS: usize = 5;
const MIN_CONTEXT_WINDOW: u32 = 16384;
const MAX_HISTORY_MESSAGES: usize = 20;

const DEFAULT_MANIFEST_JSON: &str = r#"{
  "version": "2026.12-rag-vision",
  "profiles": {
    "default": {
      "model_id": "gemma-4-e2b-it-q4_0",
      "display_name": "Personal Assistant",
      "context_cap": 16384,
      "files": [
        {
          "name": "gemma-4-E2B-it-Q4_0.gguf",
          "role": "chat",
          "url": "https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_0.gguf",
          "sha256": "8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52",
          "bytes": 2840000000
        },
        {
          "name": "mmproj-gemma-4-E2B-it-Q8_0.gguf",
          "role": "mmproj",
          "url": "https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/main/mmproj-gemma-4-E2B-it-Q8_0.gguf",
          "sha256": "",
          "bytes": 620000000
        },
        {
          "name": "bge-small-en-v1.5-f16.gguf",
          "role": "embedding",
          "url": "https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf/resolve/main/bge-small-en-v1.5-f16.gguf",
          "sha256": "f0b2fef971e8366438bfd2d9aefea1b0115919389448806d290237f638bae999",
          "bytes": 67308128
        }
      ]
    }
  }
}"#;

#[derive(Deserialize, Serialize, Clone)]
pub struct ModelFile {
    pub name: String,
    #[serde(default)]
    pub role: String,
    pub url: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Deserialize, Serialize, Clone)]
pub struct ModelProfile {
    pub model_id: String,
    pub display_name: String,
    pub context_cap: u32,
    pub files: Vec<ModelFile>,
}

#[derive(Deserialize, Serialize)]
struct Manifest {
    profiles: HashMap<String, ModelProfile>,
}

#[derive(Serialize, Clone)]
pub struct AppBootstrap {
    pub model_ready: bool,
    pub total_bytes: u64,
    pub downloaded_bytes: u64,
    pub server_status: String,
    pub last_error: Option<String>,
}

#[derive(Serialize, Clone)]
pub struct DownloadProgressPayload {
    pub downloaded: u64,
    pub total: u64,
    pub speed_bps: u64,
    pub status: String,
    pub message: Option<String>,
}

#[derive(Serialize, Clone)]
pub struct SidecarStatusPayload {
    pub status: String,
    pub message: Option<String>,
}

#[derive(Deserialize, Serialize, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub images: Vec<String>,
}

#[derive(Serialize, Clone)]
pub struct ChatStreamPayload {
    pub request_id: String,
    pub delta: String,
    pub done: bool,
    pub error: Option<String>,
}

#[derive(Serialize, Clone)]
pub struct ToolActivityPayload {
    pub request_id: String,
    pub step_id: String,
    pub label: String,
    pub status: String,
}

#[derive(Deserialize, Serialize, Clone, Debug, Default)]
#[serde(rename_all = "camelCase")]
pub struct ScreenTurnContext {
    pub frontmost_app: Option<String>,
    pub window_title: Option<String>,
    pub ocr_text: Option<String>,
    pub captured_at_ms: Option<i64>,
}

#[derive(Serialize, Clone, Debug, Default)]
#[serde(rename_all = "camelCase")]
pub struct QuickBarShownPayload {
    pub capture: Option<screen::ScreenCapturePayload>,
    pub permission_missing: bool,
    pub error: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct OverlayTargetPayload {
    pub monitor_bounds: screen::MonitorLogicalBounds,
    pub rect: Option<accessibility::LogicalRect>,
    pub label: Option<String>,
    pub step_text: Option<String>,
    pub style: String,
    pub updated_at_ms: i64,
}

struct AtomicResetGuard(Arc<AtomicBool>);
impl Drop for AtomicResetGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

#[derive(Default)]
struct ToolCallAccum {
    name: String,
    arguments: String,
}

#[derive(Default)]
struct ContentSanitizer {
    buf: String,
}

impl ContentSanitizer {
    fn push(&mut self, chunk: &str) -> String {
        self.buf.push_str(chunk);
        let mut out = String::new();

        loop {
            if self.buf.is_empty() {
                break;
            }
            if self.buf.contains("<|\"|>") {
                self.buf = self.buf.replace("<|\"|>", "");
                if self.buf.is_empty() {
                    break;
                }
            }

            if let Some(idx) = self.buf.find("<|channel>") {
                out.push_str(&self.buf[..idx]);
                self.buf.drain(..idx);
                if let Some(end_idx) = self.buf.find("<channel|>") {
                    self.buf.drain(..end_idx + "<channel|>".len());
                    continue;
                } else {
                    break;
                }
            }

            if let Some(idx) = self.buf.find("<|tool_call>") {
                out.push_str(&self.buf[..idx]);
                self.buf.drain(..idx);
                if let Some(end_idx) = self.buf.find("<tool_call|>") {
                    self.buf.drain(..end_idx + "<tool_call|>".len());
                    continue;
                } else {
                    break;
                }
            }

            let hold_from = self.buf.rfind('<').and_then(|pos| {
                let tail = &self.buf[pos..];
                if tail.len() <= 12
                    && ("<|channel>".starts_with(tail)
                        || "<|tool_call>".starts_with(tail)
                        || "<|\"|>".starts_with(tail))
                {
                    Some(pos)
                } else {
                    None
                }
            });

            if let Some(pos) = hold_from {
                out.push_str(&self.buf[..pos]);
                self.buf.drain(..pos);
                break;
            } else {
                out.push_str(&self.buf);
                self.buf.clear();
                break;
            }
        }
        out
    }

    fn flush(&mut self) -> String {
        if self.buf.starts_with("<|channel>") || self.buf.starts_with("<|tool_call>") {
            self.buf.clear();
            return String::new();
        }
        let cleaned = self.buf.replace("<|\"|>", "");
        self.buf.clear();
        cleaned
    }
}

pub struct ProcessSlot {
    pub child: Option<CommandChild>,
    pub port: Option<u16>,
    pub ready: bool,
    pub last_active: Instant,
    pub recent_logs: VecDeque<String>,
    pub last_error: Option<String>,
}

impl ProcessSlot {
    fn new() -> Self {
        Self {
            child: None,
            port: None,
            ready: false,
            last_active: Instant::now(),
            recent_logs: VecDeque::with_capacity(30),
            last_error: None,
        }
    }
}

pub struct AppState {
    pub process: Arc<StdMutex<ProcessSlot>>,
    pub embed_process: Arc<StdMutex<ProcessSlot>>,
    pub start_lock: Arc<AsyncMutex<()>>,
    pub embed_start_lock: Arc<AsyncMutex<()>>,
    pub embed_request_lock: Arc<AsyncMutex<()>>,
    pub rag_cache: Arc<rag::RagCache>,
    pub is_downloading: Arc<AtomicBool>,
    pub download_cancel: Arc<AtomicBool>,
    pub chat_cancel: Arc<AtomicBool>,
    pub active_streams: Arc<AtomicUsize>,
    pub active_embeddings: Arc<AtomicUsize>,
    pub quick_bar_see_screen: Arc<AtomicBool>,
    pub quick_bar_opening: Arc<AtomicBool>,
    pub overlay_target: Arc<StdMutex<Option<OverlayTargetPayload>>>,
    pub shutting_down: Arc<AtomicBool>,
    pub http: reqwest::Client,
}

struct DownloadFlagGuard(Arc<AtomicBool>);
impl Drop for DownloadFlagGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

struct StreamCountGuard {
    counter: Arc<AtomicUsize>,
    process: Arc<StdMutex<ProcessSlot>>,
}
impl Drop for StreamCountGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::SeqCst);
        if let Ok(mut slot) = self.process.lock() {
            slot.last_active = Instant::now();
        }
    }
}

pub struct EmbedActivityGuard {
    counter: Arc<AtomicUsize>,
    process: Arc<StdMutex<ProcessSlot>>,
}
impl EmbedActivityGuard {
    pub fn new(state: &AppState) -> Self {
        state.active_embeddings.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut slot) = state.embed_process.lock() {
            slot.last_active = Instant::now();
        }
        Self {
            counter: state.active_embeddings.clone(),
            process: state.embed_process.clone(),
        }
    }
}
impl Drop for EmbedActivityGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::SeqCst);
        if let Ok(mut slot) = self.process.lock() {
            slot.last_active = Instant::now();
        }
    }
}

fn current_profile_key() -> &'static str {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        "macos-arm64"
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        "windows-x64"
    }
    #[cfg(not(any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "windows", target_arch = "x86_64")
    )))]
    {
        "default"
    }
}

fn models_base_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("Could not resolve app storage folder: {e}"))?;
    Ok(base.join("models"))
}

fn select_profile_from_manifest(manifest: &Manifest) -> Result<ModelProfile, String> {
    let key = current_profile_key();
    manifest
        .profiles
        .get(key)
        .or_else(|| manifest.profiles.get("default"))
        .cloned()
        .ok_or_else(|| format!("No assistant profile configured for {key}"))
}

async fn resolve_profile(app: &AppHandle, http: &reqwest::Client) -> Result<ModelProfile, String> {
    let base_dir = models_base_dir(app)?;
    let _ = fs::create_dir_all(&base_dir).await;
    let cached_manifest_path = base_dir.join("cached_manifest.json");

    if let Some(url) = REMOTE_MANIFEST_URL {
        if let Ok(resp) = http.get(url).timeout(Duration::from_secs(5)).send().await {
            if let Ok(ok_resp) = resp.error_for_status() {
                if let Ok(text) = ok_resp.text().await {
                    if let Ok(manifest) = serde_json::from_str::<Manifest>(&text) {
                        let _ = fs::write(&cached_manifest_path, &text).await;
                        return select_profile_from_manifest(&manifest);
                    }
                }
            }
        }
    }

    let fallback: Manifest = serde_json::from_str(DEFAULT_MANIFEST_JSON)
        .map_err(|e| format!("Invalid configuration JSON: {e}"))?;
    select_profile_from_manifest(&fallback)
}

fn normalize_chat_history(raw: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut cleaned: Vec<ChatMessage> = Vec::with_capacity(raw.len());

    for msg in raw {
        let text = msg.content.trim();
        if text.is_empty() && msg.images.is_empty() {
            continue;
        }
        let role = if msg.role == "assistant" {
            "assistant"
        } else {
            "user"
        };

        if cleaned.is_empty() && role != "user" {
            continue;
        }

        if let Some(prev) = cleaned.last_mut() {
            if prev.role == role {
                if !text.is_empty() {
                    if !prev.content.is_empty() {
                        prev.content.push_str("\n\n");
                    }
                    prev.content.push_str(text);
                }
                prev.images.extend(msg.images.iter().cloned());
                continue;
            }
        }

        cleaned.push(ChatMessage {
            role: role.to_string(),
            content: text.to_string(),
            images: msg.images.clone(),
        });
    }

    if cleaned.len() > MAX_HISTORY_MESSAGES {
        let mut start = cleaned.len() - MAX_HISTORY_MESSAGES;
        while start < cleaned.len() && cleaned[start].role != "user" {
            start += 1;
        }
        cleaned.drain(..start);
    }

    cleaned
}

fn format_live_screen_grounding(sc: &ScreenTurnContext) -> String {
    let mut block = String::from("[LIVE SCREEN SNAPSHOT — CAPTURED JUST NOW]\n");
    block.push_str(
        "Important: The user may have switched tabs, navigated to a new page within the same app (e.g. Safari), or switched windows since earlier turns. \
Treat THIS snapshot and attached screenshot as the sole current screen state, overriding any outdated screen details mentioned in earlier messages.\n",
    );

    if let Some(app_name) = sc
        .frontmost_app
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        block.push_str(&format!("Active Frontmost Application: {app_name}\n"));
    }

    if let Some(win_title) = sc
        .window_title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        block.push_str(&format!("Active Window / Tab Title: {win_title}\n"));
    }

    if let Some(ocr) = sc
        .ocr_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let bounded_ocr: String = ocr.chars().take(5_500).collect();
        block.push_str("\nVisible Screen Text (Fresh Local OCR):\n");
        block.push_str(&bounded_ocr);
        if ocr.chars().count() > 5_500 {
            block.push_str("\n...[truncated]");
        }
        block.push('\n');
    } else {
        block.push_str(
            "\nVisible Screen Text (Fresh Local OCR): [No printed text detected; rely on the attached screenshot.]\n",
        );
    }

    block
}

async fn is_valid_gguf_header(path: &Path) -> bool {
    let Ok(mut f) = fs::File::open(path).await else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).await.is_ok() && &magic == b"GGUF"
}

async fn sha256_file_streaming(
    path: &Path,
    cancel: Option<&AtomicBool>,
) -> Result<String, String> {
    let mut file = fs::File::open(path)
        .await
        .map_err(|e| format!("Unable to open downloaded file for verification: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];

    loop {
        if let Some(flag) = cancel {
            if flag.load(Ordering::SeqCst) {
                return Err("Setup paused.".into());
            }
        }
        let n = file
            .read(&mut buf)
            .await
            .map_err(|e| format!("Disk read error during file check: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

async fn is_file_verified(dir: &Path, mf: &ModelFile) -> bool {
    let file_path = dir.join(&mf.name);
    let stamp_path = dir.join(format!("{}.verified", mf.name));
    let Ok(meta) = fs::metadata(&file_path).await else {
        return false;
    };

    if mf.sha256.trim().is_empty() {
        let expected_stamp = format!("gguf:{}", meta.len());
        if let Ok(saved_stamp) = fs::read_to_string(&stamp_path).await {
            if saved_stamp.trim() == expected_stamp {
                return true;
            }
        }
        if meta.len() > 1024 * 1024 && is_valid_gguf_header(&file_path).await {
            let _ = fs::write(&stamp_path, expected_stamp).await;
            return true;
        }
        return false;
    }

    let expected_stamp = format!("{}:{}", mf.sha256.to_lowercase(), meta.len());
    if let Ok(saved_stamp) = fs::read_to_string(&stamp_path).await {
        if saved_stamp.trim() == expected_stamp {
            return true;
        }
    }

    if let Ok(actual_hash) = sha256_file_streaming(&file_path, None).await {
        if actual_hash == mf.sha256.to_lowercase() {
            let _ = fs::write(&stamp_path, expected_stamp).await;
            return true;
        }
    }
    false
}

async fn is_profile_ready(app: &AppHandle, profile: &ModelProfile) -> Result<bool, String> {
    let dir = models_base_dir(app)?.join(&profile.model_id);
    for mf in &profile.files {
        if !is_file_verified(&dir, mf).await {
            return Ok(false);
        }
    }
    Ok(true)
}

fn chat_weight_path(dir: &Path, profile: &ModelProfile) -> PathBuf {
    profile
        .files
        .iter()
        .find(|f| f.role == "chat" || (f.role.is_empty() && f.name.ends_with(".gguf")))
        .map(|f| dir.join(&f.name))
        .unwrap_or_else(|| dir.join(&profile.files[0].name))
}

fn mmproj_weight_path(dir: &Path, profile: &ModelProfile) -> Option<PathBuf> {
    profile
        .files
        .iter()
        .find(|f| f.role == "mmproj")
        .map(|f| dir.join(&f.name))
}

fn embedding_weight_path(dir: &Path, profile: &ModelProfile) -> Option<PathBuf> {
    profile
        .files
        .iter()
        .find(|f| f.role == "embedding")
        .map(|f| dir.join(&f.name))
}

fn pick_available_port(preferred: u16) -> Result<u16, String> {
    if let Ok(listener) = TcpListener::bind(("127.0.0.1", preferred)) {
        drop(listener);
        return Ok(preferred);
    }
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| format!("Failed to allocate a local background port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Failed to inspect local socket address: {e}"))?
        .port();
    drop(listener);
    Ok(port)
}

fn emit_sidecar_status(app: &AppHandle, status: &str, message: Option<String>) {
    let _ = app.emit(
        "sidecar-status",
        SidecarStatusPayload {
            status: status.to_string(),
            message,
        },
    );
}

async fn start_sidecar_and_wait(
    app: &AppHandle,
    state: &AppState,
    profile: &ModelProfile,
) -> Result<u16, String> {
    let _guard = state.start_lock.lock().await;

    {
        let mut slot = state.process.lock().map_err(|_| "Internal state lock error")?;
        slot.last_active = Instant::now();
        if slot.child.is_some() && slot.ready {
            if let Some(p) = slot.port {
                return Ok(p);
            }
        }
        if let Some(stale) = slot.child.take() {
            let _ = stale.kill();
        }
        slot.ready = false;
        slot.last_error = None;
        slot.recent_logs.clear();
    }

    let dir = models_base_dir(app)?.join(&profile.model_id);
    if !is_profile_ready(app, profile).await? {
        return Err("Assistant setup is incomplete. Please finish downloading first.".into());
    }

    let weight_path = chat_weight_path(&dir, profile);
    let port = pick_available_port(PREFERRED_PORT)?;
    emit_sidecar_status(app, "starting", None);

    let effective_ctx = profile.context_cap.max(MIN_CONTEXT_WINDOW);
    let mut server_args = vec![
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "-m".to_string(),
        weight_path.to_string_lossy().to_string(),
        "-c".to_string(),
        effective_ctx.to_string(),
        "-np".to_string(),
        "1".to_string(),
        "-ngl".to_string(),
        "99".to_string(),
        "--jinja".to_string(),
    ];

    if let Some(mmproj) = mmproj_weight_path(&dir, profile) {
        if fs::try_exists(&mmproj).await.unwrap_or(false) {
            server_args.push("--mmproj".to_string());
            server_args.push(mmproj.to_string_lossy().to_string());
        }
    }

    let sidecar_cmd = app
        .shell()
        .sidecar("llama-server")
        .map_err(|e| {
            format!(
                "Assistant engine binary missing ({e}). Check that llama-server is placed in src-tauri/binaries/."
            )
        })?
        .args(&server_args);

    let (mut rx, child) = sidecar_cmd
        .spawn()
        .map_err(|e| format!("Could not start local assistant engine: {e}"))?;

    {
        let mut slot = state.process.lock().map_err(|_| "Internal state lock error")?;
        slot.child = Some(child);
        slot.port = Some(port);
        slot.ready = false;
        slot.last_active = Instant::now();
    }

    let proc_for_rx = state.process.clone();
    let shutting_down_for_rx = state.shutting_down.clone();
    let app_for_rx = app.clone();
    tauri::async_runtime::spawn(async move {
        while let Some(event) = rx.recv().await {
            match event {
                CommandEvent::Stdout(bytes) | CommandEvent::Stderr(bytes) => {
                    let line = String::from_utf8_lossy(&bytes).trim().to_string();
                    if !line.is_empty() {
                        if let Ok(mut slot) = proc_for_rx.lock() {
                            if slot.recent_logs.len() >= 30 {
                                slot.recent_logs.pop_front();
                            }
                            slot.recent_logs.push_back(line);
                        }
                    }
                }
                CommandEvent::Terminated(payload) => {
                    let was_ready = if let Ok(mut slot) = proc_for_rx.lock() {
                        let prev_ready = slot.ready;
                        slot.child = None;
                        slot.ready = false;
                        if !shutting_down_for_rx.load(Ordering::SeqCst) && !prev_ready {
                            let tail: Vec<String> =
                                slot.recent_logs.iter().rev().take(5).cloned().collect();
                            let detail = if tail.is_empty() {
                                format!("Engine exited early (code {:?})", payload.code)
                            } else {
                                tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
                            };
                            slot.last_error = Some(detail);
                        }
                        prev_ready
                    } else {
                        false
                    };

                    if !shutting_down_for_rx.load(Ordering::SeqCst) && was_ready {
                        emit_sidecar_status(&app_for_rx, "sleeping", None);
                    }
                    break;
                }
                _ => {}
            }
        }
    });

    let health_url = format!("http://127.0.0.1:{port}/health");
    for _ in 0..180 {
        {
            let slot = state.process.lock().map_err(|_| "Internal state lock error")?;
            if slot.child.is_none() {
                let err_msg = slot.last_error.clone().unwrap_or_else(|| {
                    "Assistant engine stopped unexpectedly during startup.".into()
                });
                emit_sidecar_status(app, "error", Some(err_msg.clone()));
                return Err(err_msg);
            }
        }

        if let Ok(resp) = state
            .http
            .get(&health_url)
            .timeout(Duration::from_millis(1500))
            .send()
            .await
        {
            if resp.status().is_success() {
                {
                    let mut slot = state.process.lock().map_err(|_| "Internal state lock error")?;
                    slot.ready = true;
                    slot.last_active = Instant::now();
                }
                emit_sidecar_status(app, "ready", None);
                return Ok(port);
            }
        }
        tokio::time::sleep(Duration::from_millis(350)).await;
    }

    if let Ok(mut slot) = state.process.lock() {
        if let Some(child) = slot.child.take() {
            let _ = child.kill();
        }
        slot.ready = false;
    }
    let msg = "The assistant took too long to warm up. Please try reconnecting.".to_string();
    emit_sidecar_status(app, "error", Some(msg.clone()));
    Err(msg)
}

pub async fn restart_embedding_sidecar(app: &AppHandle, state: &AppState) -> Result<u16, String> {
    if let Ok(mut slot) = state.embed_process.lock() {
        slot.ready = false;
        if let Some(child) = slot.child.take() {
            let _ = child.kill();
        }
    }
    ensure_embedding_sidecar(app, state).await
}

pub async fn ensure_embedding_sidecar(app: &AppHandle, state: &AppState) -> Result<u16, String> {
    let _guard = state.embed_start_lock.lock().await;

    {
        let mut slot = state
            .embed_process
            .lock()
            .map_err(|_| "Embedding state lock error")?;
        slot.last_active = Instant::now();
        if slot.child.is_some() && slot.ready {
            if let Some(p) = slot.port {
                return Ok(p);
            }
        }
        if let Some(stale) = slot.child.take() {
            let _ = stale.kill();
        }
        slot.ready = false;
        slot.last_error = None;
        slot.recent_logs.clear();
    }

    let profile = resolve_profile(app, &state.http).await?;
    let dir = models_base_dir(app)?.join(&profile.model_id);
    let embed_path = embedding_weight_path(&dir, &profile)
        .ok_or_else(|| "No local embedding model configured in manifest.".to_string())?;

    if !fs::try_exists(&embed_path).await.unwrap_or(false) {
        return Err(
            "Local embedding model is not downloaded yet. Complete the initial model setup first."
                .into(),
        );
    }

    let port = pick_available_port(PREFERRED_EMBED_PORT)?;
    let port_arg = port.to_string();
    let model_arg = embed_path.to_string_lossy().to_string();

    let sidecar_cmd = app
        .shell()
        .sidecar("llama-server")
        .map_err(|e| format!("Assistant engine binary missing ({e})."))?
        .args([
            "--host",
            "127.0.0.1",
            "--port",
            &port_arg,
            "-m",
            &model_arg,
            "--embeddings",
            "--pooling",
            "cls",
            "-np",
            "4",
            "-c",
            "2048",
            "-b",
            "2048",
            "-ub",
            "2048",
            "-ngl",
            "99",
        ]);

    let (mut rx, child) = sidecar_cmd
        .spawn()
        .map_err(|e| format!("Could not start local embedding engine: {e}"))?;

    {
        let mut slot = state
            .embed_process
            .lock()
            .map_err(|_| "Embedding state lock error")?;
        slot.child = Some(child);
        slot.port = Some(port);
        slot.ready = false;
        slot.last_active = Instant::now();
    }

    let proc_for_rx = state.embed_process.clone();
    tauri::async_runtime::spawn(async move {
        while let Some(event) = rx.recv().await {
            match event {
                CommandEvent::Stdout(bytes) | CommandEvent::Stderr(bytes) => {
                    let line = String::from_utf8_lossy(&bytes).trim().to_string();
                    if !line.is_empty() {
                        if let Ok(mut slot) = proc_for_rx.lock() {
                            if slot.recent_logs.len() >= 20 {
                                slot.recent_logs.pop_front();
                            }
                            slot.recent_logs.push_back(line);
                        }
                    }
                }
                CommandEvent::Terminated(payload) => {
                    if let Ok(mut slot) = proc_for_rx.lock() {
                        if !slot.ready {
                            slot.last_error =
                                Some(format!("Embedding server exited (code {:?})", payload.code));
                        }
                        slot.child = None;
                        slot.ready = false;
                    }
                    break;
                }
                _ => {}
            }
        }
    });

    let health_url = format!("http://127.0.0.1:{port}/health");
    for _ in 0..90 {
        {
            let slot = state
                .embed_process
                .lock()
                .map_err(|_| "Embedding state lock error")?;
            if slot.child.is_none() {
                return Err(slot
                    .last_error
                    .clone()
                    .unwrap_or_else(|| "Embedding engine exited unexpectedly.".into()));
            }
        }

        if let Ok(resp) = state
            .http
            .get(&health_url)
            .timeout(Duration::from_millis(1000))
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(mut slot) = state.embed_process.lock() {
                    slot.ready = true;
                    slot.last_active = Instant::now();
                }
                return Ok(port);
            }
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    if let Ok(mut slot) = state.embed_process.lock() {
        if let Some(child) = slot.child.take() {
            let _ = child.kill();
        }
        slot.ready = false;
    }
    Err("Local embedding engine timed out during startup.".into())
}

// ---------------- TAURI COMMANDS ----------------

#[tauri::command]
async fn get_initial_state(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<AppBootstrap, String> {
    let profile = resolve_profile(&app, &state.http).await?;
    let dir = models_base_dir(&app)?.join(&profile.model_id);
    let ready = is_profile_ready(&app, &profile).await?;

    let mut total_bytes = 0u64;
    let mut downloaded_bytes = 0u64;
    for mf in &profile.files {
        total_bytes += mf.bytes;
        let final_p = dir.join(&mf.name);
        let part_p = dir.join(format!("{}.part", mf.name));
        if let Ok(m) = fs::metadata(&final_p).await {
            downloaded_bytes += m.len();
        } else if let Ok(m) = fs::metadata(&part_p).await {
            downloaded_bytes += m.len();
        }
    }

    let (server_status, last_error) = {
        let slot = state.process.lock().map_err(|_| "Internal state lock error")?;
        let status = if slot.child.is_some() && slot.ready {
            "ready"
        } else if slot.child.is_some() {
            "starting"
        } else if ready {
            "sleeping"
        } else {
            "stopped"
        };
        (status.to_string(), slot.last_error.clone())
    };

    Ok(AppBootstrap {
        model_ready: ready,
        total_bytes,
        downloaded_bytes,
        server_status,
        last_error,
    })
}

#[tauri::command]
async fn cancel_download(state: State<'_, AppState>) -> Result<(), String> {
    state.download_cancel.store(true, Ordering::SeqCst);
    Ok(())
}

#[tauri::command]
async fn download_model(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    if state
        .is_downloading
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err("Setup download is already running.".into());
    }
    let _dl_guard = DownloadFlagGuard(state.is_downloading.clone());
    state.download_cancel.store(false, Ordering::SeqCst);

    let profile = resolve_profile(&app, &state.http).await?;
    let dir = models_base_dir(&app)?.join(&profile.model_id);
    fs::create_dir_all(&dir)
        .await
        .map_err(|e| format!("Could not create storage directory: {e}"))?;

    let grand_total: u64 = profile.files.iter().map(|f| f.bytes).sum();
    let mut completed_prior_files = 0u64;

    for mf in &profile.files {
        if is_file_verified(&dir, mf).await {
            let final_len = fs::metadata(dir.join(&mf.name))
                .await
                .map(|m| m.len())
                .unwrap_or(mf.bytes);
            completed_prior_files += final_len;
            continue;
        }

        let final_path = dir.join(&mf.name);
        let part_path = dir.join(format!("{}.part", mf.name));
        let stamp_path = dir.join(format!("{}.verified", mf.name));

        let mut existing_len = fs::metadata(&part_path).await.map(|m| m.len()).unwrap_or(0);

        let mut req = state.http.get(&mf.url);
        if existing_len > 0 {
            req = req.header(reqwest::header::RANGE, format!("bytes={existing_len}-"));
        }

        let mut resp = req
            .send()
            .await
            .map_err(|e| format!("Network connection error: {e}"))?;

        if resp.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
            let part_ok = if mf.sha256.trim().is_empty() {
                existing_len > 1024 * 1024 && is_valid_gguf_header(&part_path).await
            } else {
                sha256_file_streaming(&part_path, Some(&state.download_cancel))
                    .await
                    .map(|h| h == mf.sha256.to_lowercase())
                    .unwrap_or(false)
            };

            if part_ok {
                fs::rename(&part_path, &final_path)
                    .await
                    .map_err(|e| format!("Could not finalize assistant files: {e}"))?;
                let len = fs::metadata(&final_path).await.map(|m| m.len()).unwrap_or(0);
                let stamp = if mf.sha256.trim().is_empty() {
                    format!("gguf:{len}")
                } else {
                    format!("{}:{len}", mf.sha256.to_lowercase())
                };
                let _ = fs::write(&stamp_path, stamp).await;
                completed_prior_files += len;
                continue;
            }
            let _ = fs::remove_file(&part_path).await;
            existing_len = 0;
            resp = state
                .http
                .get(&mf.url)
                .send()
                .await
                .map_err(|e| format!("Network error while retrying download: {e}"))?;
        }

        if !resp.status().is_success() {
            let err = format!("Download server returned HTTP {}", resp.status());
            let _ = app.emit(
                "model-download-progress",
                DownloadProgressPayload {
                    downloaded: completed_prior_files + existing_len,
                    total: grand_total,
                    speed_bps: 0,
                    status: "error".into(),
                    message: Some(err.clone()),
                },
            );
            return Err(err);
        }

        let is_partial = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
        let (mut downloaded, file_total, mut file) = if is_partial {
            let total = resp
                .content_length()
                .map(|rem| existing_len + rem)
                .unwrap_or(mf.bytes);
            let f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&part_path)
                .await
                .map_err(|e| format!("Cannot resume partial download file: {e}"))?;
            (existing_len, total, f)
        } else {
            let total = resp.content_length().unwrap_or(mf.bytes);
            let f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&part_path)
                .await
                .map_err(|e| format!("Cannot write download file to disk: {e}"))?;
            (0u64, total, f)
        };

        let mut stream = resp.bytes_stream();
        let mut last_emit = Instant::now();
        let mut bytes_since_emit = 0u64;

        loop {
            if state.download_cancel.load(Ordering::SeqCst) {
                let _ = file.flush().await;
                let _ = app.emit(
                    "model-download-progress",
                    DownloadProgressPayload {
                        downloaded: completed_prior_files + downloaded,
                        total: grand_total,
                        speed_bps: 0,
                        status: "paused".into(),
                        message: None,
                    },
                );
                return Err("Download paused.".into());
            }

            let next_chunk =
                tokio::time::timeout(Duration::from_secs(CHUNK_TIMEOUT_SECS), stream.next())
                    .await
                    .map_err(|_| {
                        "Connection stalled. Progress is saved — check your Wi-Fi and click Continue."
                            .to_string()
                    })?;

            let Some(chunk_res) = next_chunk else {
                break;
            };

            let chunk = chunk_res.map_err(|e| {
                format!("Download interrupted ({e}). Progress is saved — click Continue.")
            })?;

            file.write_all(&chunk)
                .await
                .map_err(|e| format!("Disk write error (check available storage space): {e}"))?;

            let len = chunk.len() as u64;
            downloaded += len;
            bytes_since_emit += len;

            let elapsed = last_emit.elapsed();
            if elapsed >= Duration::from_millis(150) {
                let speed_bps = ((bytes_since_emit as f64) / elapsed.as_secs_f64()) as u64;
                let _ = app.emit(
                    "model-download-progress",
                    DownloadProgressPayload {
                        downloaded: completed_prior_files + downloaded,
                        total: grand_total.max(completed_prior_files + file_total),
                        speed_bps,
                        status: "downloading".into(),
                        message: None,
                    },
                );
                last_emit = Instant::now();
                bytes_since_emit = 0;
            }
        }

        file.flush()
            .await
            .map_err(|e| format!("Failed saving downloaded file: {e}"))?;
        drop(file);

        let _ = app.emit(
            "model-download-progress",
            DownloadProgressPayload {
                downloaded: completed_prior_files + downloaded,
                total: grand_total.max(completed_prior_files + downloaded),
                speed_bps: 0,
                status: "verifying".into(),
                message: None,
            },
        );

        let stamp_prefix = if mf.sha256.trim().is_empty() {
            if !is_valid_gguf_header(&part_path).await {
                let _ = fs::remove_file(&part_path).await;
                let err = format!(
                    "Downloaded file '{}' was not a valid GGUF file and has been reset. Please try again.",
                    mf.name
                );
                let _ = app.emit(
                    "model-download-progress",
                    DownloadProgressPayload {
                        downloaded: completed_prior_files,
                        total: grand_total,
                        speed_bps: 0,
                        status: "error".into(),
                        message: Some(err.clone()),
                    },
                );
                return Err(err);
            }
            "gguf".to_string()
        } else {
            let actual_hash =
                sha256_file_streaming(&part_path, Some(&state.download_cancel)).await?;
            if actual_hash != mf.sha256.to_lowercase() {
                let _ = fs::remove_file(&part_path).await;
                let err =
                    "Downloaded file was incomplete or corrupted and has been reset. Please try again."
                        .to_string();
                let _ = app.emit(
                    "model-download-progress",
                    DownloadProgressPayload {
                        downloaded: completed_prior_files,
                        total: grand_total,
                        speed_bps: 0,
                        status: "error".into(),
                        message: Some(err.clone()),
                    },
                );
                return Err(err);
            }
            mf.sha256.to_lowercase()
        };

        fs::rename(&part_path, &final_path)
            .await
            .map_err(|e| format!("Could not finalize assistant installation: {e}"))?;
        let final_len = fs::metadata(&final_path)
            .await
            .map(|m| m.len())
            .unwrap_or(downloaded);
        let _ = fs::write(&stamp_path, format!("{stamp_prefix}:{final_len}")).await;
        completed_prior_files += final_len;
    }

    let _ = app.emit(
        "model-download-progress",
        DownloadProgressPayload {
            downloaded: 1,
            total: 1,
            speed_bps: 0,
            status: "ready".into(),
            message: None,
        },
    );

    start_sidecar_and_wait(&app, &state, &profile).await?;
    Ok(())
}

#[tauri::command]
async fn ensure_sidecar_running(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    let profile = resolve_profile(&app, &state.http).await?;
    start_sidecar_and_wait(&app, &state, &profile).await?;
    Ok(())
}

#[tauri::command]
async fn stop_chat_stream(state: State<'_, AppState>) -> Result<(), String> {
    state.chat_cancel.store(true, Ordering::SeqCst);
    Ok(())
}

#[tauri::command]
async fn get_searxng_url(app: AppHandle) -> Result<Option<String>, String> {
    Ok(tools::load_assistant_config(&app).await.searxng_url)
}

#[tauri::command]
async fn set_searxng_url(app: AppHandle, url: Option<String>) -> Result<String, String> {
    tools::save_searxng_url(&app, url).await
}

// --- Local Document & OCR RAG Commands ---

#[tauri::command]
async fn ingest_document_bytes(
    app: AppHandle,
    state: State<'_, AppState>,
    thread_id: String,
    file_name: String,
    bytes_base64: String,
) -> Result<rag::IndexedDocument, String> {
    let raw_bytes = base64::engine::general_purpose::STANDARD
        .decode(bytes_base64.trim())
        .map_err(|e| format!("Invalid Base64 file payload: {e}"))?;

    rag::ingest_bytes(&app, &state, &thread_id, &file_name, raw_bytes).await
}

#[tauri::command]
async fn ingest_document_paths(
    app: AppHandle,
    state: State<'_, AppState>,
    thread_id: String,
    paths: Vec<String>,
) -> Result<Vec<rag::IndexedDocument>, String> {
    let mut indexed = Vec::with_capacity(paths.len());
    for p in paths {
        let doc = rag::ingest_file_from_path(&app, &state, &thread_id, &p).await?;
        indexed.push(doc);
    }
    Ok(indexed)
}

#[tauri::command]
async fn list_thread_documents(
    app: AppHandle,
    state: State<'_, AppState>,
    thread_id: String,
) -> Result<Vec<rag::IndexedDocument>, String> {
    rag::list_documents(&app, &state.rag_cache, &thread_id).await
}

#[tauri::command]
async fn list_thread_attachments(
    app: AppHandle,
    state: State<'_, AppState>,
    thread_id: String,
) -> Result<Vec<rag::ArchivedAttachment>, String> {
    rag::list_attachments(&app, &state.rag_cache, &thread_id).await
}

#[tauri::command]
async fn remove_thread_document(
    app: AppHandle,
    state: State<'_, AppState>,
    thread_id: String,
    doc_id: String,
) -> Result<Vec<rag::IndexedDocument>, String> {
    rag::remove_document(&app, &state.rag_cache, &thread_id, &doc_id).await
}

// --- Chat Thread Storage Commands ---

#[tauri::command]
async fn list_chat_threads(app: AppHandle) -> Result<Vec<threads::ChatThreadSummary>, String> {
    threads::list_threads(&app).await
}

#[tauri::command]
async fn load_chat_thread(
    app: AppHandle,
    thread_id: String,
) -> Result<threads::StoredChatThread, String> {
    threads::load_thread(&app, &thread_id).await
}

fn strip_base64_image_urls(input: &str) -> String {
    if !input.contains("data:image/") {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find("data:image/") {
        out.push_str(&rest[..start]);
        let after_prefix = &rest[start..];
        let end = after_prefix
            .find(|c: char| c.is_whitespace() || matches!(c, ')' | '"' | '\'' | '>' | ']'))
            .unwrap_or(after_prefix.len());
        rest = &after_prefix[end..];
    }
    out.push_str(rest);
    out.trim().to_string()
}

#[tauri::command]
async fn save_chat_thread(
    app: AppHandle,
    mut thread: threads::StoredChatThread,
) -> Result<threads::ChatThreadSummary, String> {
    for msg in &mut thread.messages {
        if msg.content.contains("data:image/") {
            msg.content = strip_base64_image_urls(&msg.content);
        }
    }
    threads::save_thread(&app, thread).await
}

#[tauri::command]
async fn rename_chat_thread(
    app: AppHandle,
    thread_id: String,
    title: String,
) -> Result<threads::ChatThreadSummary, String> {
    threads::rename_thread(&app, &thread_id, &title).await
}

#[tauri::command]
async fn delete_chat_thread(
    app: AppHandle,
    state: State<'_, AppState>,
    thread_id: String,
) -> Result<(), String> {
    rag::delete_thread_index(&app, &state.rag_cache, &thread_id).await;
    threads::delete_thread(&app, &thread_id).await
}

#[tauri::command]
async fn clear_chat_memory(_thread_id: Option<String>) -> Result<(), String> {
    Ok(())
}

#[tauri::command]
async fn send_chat_stream(
    app: AppHandle,
    window: WebviewWindow,
    state: State<'_, AppState>,
    request_id: String,
    thread_id: String,
    messages: Vec<ChatMessage>,
    allow_online_tools: bool,
    response_style: Option<String>,
    language: Option<String>,
    user_name: Option<String>,
    screen_context: Option<ScreenTurnContext>,
    voice_mode: Option<bool>,
    allow_screen_actions: Option<bool>,
) -> Result<(), String> {
    state.chat_cancel.store(false, Ordering::SeqCst);
    // From here on an older request that is still winding down may no longer click anything.
    let request_serial = screen_tools::begin_request();
    let clean_history = normalize_chat_history(&messages);
    if clean_history.is_empty() {
        return Err("Message cannot be empty.".into());
    }

    let profile = resolve_profile(&app, &state.http).await?;
    let port = start_sidecar_and_wait(&app, &state, &profile).await?;

    // The assistant may point at and press things on screen only in a quick-bar turn about the
    // screen, and only while the user has "See screen" switched on. Checked here, not just in
    // the UI.
    let screen_actions_allowed = allow_screen_actions.unwrap_or(false)
        && screen_context.is_some()
        && window.label() == QUICK_BAR_LABEL
        && state.quick_bar_see_screen.load(Ordering::SeqCst);
    let mut screen_session: Option<screen_tools::ScreenSession> = if screen_actions_allowed {
        let latest_user_text = clean_history
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.content.clone())
            .unwrap_or_default();
        let controls = screen_tools::inspect_screen(&app, false).await.ok();
        Some(screen_tools::ScreenSession::new(
            &request_id,
            request_serial,
            &latest_user_text,
            controls,
        ))
    } else {
        None
    };

    state.active_streams.fetch_add(1, Ordering::SeqCst);
    let _stream_guard = StreamCountGuard {
        counter: state.active_streams.clone(),
        process: state.process.clone(),
    };

    let attached_docs = rag::list_documents(&app, &state.rag_cache, &thread_id)
        .await
        .unwrap_or_default();

    let mut auto_rag_passages = Vec::new();
    if !attached_docs.is_empty() {
        if let Some(last_user) = clean_history.iter().rev().find(|m| m.role == "user") {
            let step_id = "local_rag_retrieve".to_string();
            let doc_count = attached_docs.len();
            let _ = app.emit(
                "chat-tool-activity",
                ToolActivityPayload {
                    request_id: request_id.clone(),
                    step_id: step_id.clone(),
                    label: format!("Searching {doc_count} attached local document(s)..."),
                    status: "running".into(),
                },
            );

            if let Ok(hits) = rag::search_thread_documents(
                &app,
                &state,
                &thread_id,
                &last_user.content,
                None,
                6,
            )
            .await
            {
                auto_rag_passages = hits;
            }

            let _ = app.emit(
                "chat-tool-activity",
                ToolActivityPayload {
                    request_id: request_id.clone(),
                    step_id,
                    label: format!(
                        "Retrieved {} passage(s) from {} local document(s)",
                        auto_rag_passages.len(),
                        doc_count
                    ),
                    status: "done".into(),
                },
            );
        }
    }

    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let mut has_indexed_docs = !attached_docs.is_empty();

    let mut system_prompt = tools::build_system_prompt(
        allow_online_tools,
        &attached_docs,
        &auto_rag_passages,
        response_style.as_deref(),
        language.as_deref(),
        user_name.as_deref(),
    );

    if screen_context.is_some() {
        system_prompt.push_str("\n\n=== DYNAMIC LIVE SCREEN MODE ===\n");
        system_prompt.push_str(
            "The user is sharing live snapshots of their active monitor as they navigate across tabs, pages, and applications.\n\
- The latest user message includes `[LIVE SCREEN SNAPSHOT — CAPTURED JUST NOW]` along with the current screenshot and freshly extracted OCR text.\n\
- Whenever the current screenshot, window/tab title, or OCR differs from what was discussed in earlier turns, ALWAYS trust the latest snapshot and never repeat stale screen content from previous messages.\n\
- When you tell the user which control to use, write its label exactly as it appears on screen inside double quotes, for example: Click \"Export\". The app highlights the first quoted label it can find on screen.\n",
        );
        if screen_session.is_some() {
            system_prompt.push_str(screen_tools::SYSTEM_RULES);
        } else {
            system_prompt.push_str(
                "- You cannot click, type or scroll in this conversation; never claim that you clicked or opened something. Tell the user which control to use instead.\n",
            );
        }
    } else if window.label() == QUICK_BAR_LABEL {
        // The quick bar can act on the screen, just not in this turn: say how to enable it
        // instead of leaving the model to answer that it is unable to click.
        system_prompt.push_str(
            "\n\n=== SCREEN ===\n\
- You cannot see the user's screen in this turn. If they ask you to click, open, go to or point at something on their screen, tell them to switch on \"See screen\" in the quick bar and ask again; with it on you can do that for them. Never claim that you clicked or opened something.\n",
        );
    }

    if voice_mode.unwrap_or(false) {
        system_prompt.push_str("\n\n=== LIVE CONCURRENT VOICE CALL MODE ===\n");
        if screen_context.is_some() {
            system_prompt.push_str(
                "You are in a real-time two-way voice conversation while seeing the user's active screen, and your reply streams directly into Text-to-Speech.\n\
- Start with a natural, direct opening clause so speech begins right away.\n\
- Give only the next 1 or 2 concrete steps, using exact visible button labels and tabs from the CURRENT snapshot.\n\
- Keep replies to 1 or 2 short spoken sentences (about 35 words); add detail only when the user asks.\n\
- If your previous reply was interrupted mid-sentence, pivot directly to what the user just asked without repeating the interrupted answer.\n\
- Avoid Markdown tables, raw URLs, or symbol clutter.",
            );
        } else {
            system_prompt.push_str(
                "You are in a real-time two-way voice conversation and your reply streams directly into Text-to-Speech.\n\
- Start with a direct, natural conversational sentence so spoken audio begins right away.\n\
- Keep replies to 1 or 2 short spoken sentences (about 35 words); add detail only when the user asks.\n\
- If your previous reply was cut off because the user interrupted, respond directly to their new thought without repeating yourself.",
            );
        }
    }

    let mut api_messages: Vec<serde_json::Value> = Vec::with_capacity(clean_history.len() + 8);
    api_messages.push(serde_json::json!({
        "role": "system",
        "content": system_prompt
    }));

    let model_dir = models_base_dir(&app)?.join(&profile.model_id);
    let vision_ready = match mmproj_weight_path(&model_dir, &profile) {
        Some(p) => fs::try_exists(&p).await.unwrap_or(false),
        None => false,
    };

    let is_screen_qa = screen_context.is_some();
    let screen_turn_grounding = screen_context.as_ref().map(|sc| {
        let mut block = format_live_screen_grounding(sc);
        if let Some(controls) = screen_session.as_ref().and_then(|s| s.controls_block()) {
            block.push('\n');
            block.push_str(&controls);
            block.push('\n');
        }
        block
    });
    let last_user_idx = clean_history.iter().rposition(|m| m.role == "user");
    let msg_count = clean_history.len();

    for (idx, m) in clean_history.iter().enumerate() {
        let is_latest_user = m.role == "user" && Some(idx) == last_user_idx;

        // Strict 1-screenshot sliding window for screen Q&A: attach ONLY the latest capture on the final turn
        let include_images = if is_screen_qa {
            vision_ready && is_latest_user && !m.images.is_empty()
        } else {
            vision_ready && m.role == "user" && !m.images.is_empty() && idx + 3 >= msg_count
        };

        let effective_text = if is_screen_qa && is_latest_user {
            let base_q = if m.content.trim().is_empty() {
                "Explain what is currently on my screen."
            } else {
                m.content.as_str()
            };
            match screen_turn_grounding.as_deref() {
                Some(grounding) => format!(
                    "{grounding}\nUser question about the current screen:\n{base_q}"
                ),
                None => base_q.to_string(),
            }
        } else if m.content.trim().is_empty() {
            "Analyze the attached image(s).".to_string()
        } else {
            m.content.clone()
        };

        if include_images {
            let selected_images: Vec<&String> = if is_screen_qa {
                m.images.last().into_iter().collect()
            } else {
                m.images.iter().collect()
            };

            let mut parts = Vec::with_capacity(selected_images.len() + 1);
            for data_url in selected_images {
                parts.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": { "url": data_url }
                }));
            }
            parts.push(serde_json::json!({
                "type": "text",
                "text": effective_text
            }));
            api_messages.push(serde_json::json!({
                "role": "user",
                "content": parts
            }));
        } else {
            api_messages.push(serde_json::json!({
                "role": m.role,
                "content": effective_text
            }));
        }
    }

    // Operating the screen takes one model round per step, so those requests get more rounds.
    let max_tool_rounds = if screen_session.is_some() {
        screen_tools::MAX_TOOL_ROUNDS
    } else {
        MAX_TOOL_ROUNDS
    };

    for round in 0..=max_tool_rounds {
        if state.chat_cancel.load(Ordering::SeqCst) {
            let _ = app.emit(
                "chat-stream",
                ChatStreamPayload {
                    request_id,
                    delta: String::new(),
                    done: true,
                    error: None,
                },
            );
            return Ok(());
        }

        let mut tool_defs = tools::tool_definitions(allow_online_tools, has_indexed_docs);
        if screen_session.is_some() {
            tool_defs.extend(screen_tools::tool_definitions());
        }
        let allow_tools_this_round = round < max_tool_rounds;
        let body = if allow_tools_this_round {
            serde_json::json!({
                "messages": api_messages,
                "tools": tool_defs,
                "tool_choice": "auto",
                "stream": true,
                "temperature": 0.15,
                "top_p": 0.95
            })
        } else {
            serde_json::json!({
                "messages": api_messages,
                "stream": true,
                "temperature": 0.3,
                "top_p": 0.95
            })
        };

        let resp = state
            .http
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Lost connection to local assistant engine: {e}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_body = resp.text().await.unwrap_or_default();
            return Err(format!("Assistant engine error ({status}): {err_body}"));
        }

        let mut stream = resp.bytes_stream();
        let mut pending: Vec<u8> = Vec::with_capacity(1024);
        let mut sanitizer = ContentSanitizer::default();
        let mut assistant_text = String::new();
        let mut tool_calls_map: BTreeMap<usize, ToolCallAccum> = BTreeMap::new();

        'sse: while let Some(chunk_res) = stream.next().await {
            if state.chat_cancel.load(Ordering::SeqCst) {
                let _ = app.emit(
                    "chat-stream",
                    ChatStreamPayload {
                        request_id,
                        delta: String::new(),
                        done: true,
                        error: None,
                    },
                );
                return Ok(());
            }

            let chunk = chunk_res.map_err(|e| format!("Response stream interrupted: {e}"))?;
            pending.extend_from_slice(&chunk);

            while let Some(nl_idx) = pending.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = pending.drain(..=nl_idx).collect();
                let line = String::from_utf8_lossy(&line_bytes);
                let trimmed = line.trim();

                let Some(raw_data) = trimmed.strip_prefix("data:") else {
                    continue;
                };
                let data = raw_data.trim();
                if data == "[DONE]" {
                    break 'sse;
                }

                let Ok(parsed) = serde_json::from_str::<serde_json::Value>(data) else {
                    continue;
                };
                let delta = &parsed["choices"][0]["delta"];

                if let Some(tc_arr) = delta["tool_calls"].as_array() {
                    for tc in tc_arr {
                        let idx = tc["index"].as_u64().unwrap_or(0) as usize;
                        let entry = tool_calls_map.entry(idx).or_default();
                        if let Some(fn_name) = tc["function"]["name"].as_str() {
                            if entry.name.is_empty() && !fn_name.is_empty() {
                                entry.name = fn_name.to_string();
                            }
                        }
                        if let Some(fn_args) = tc["function"]["arguments"].as_str() {
                            entry.arguments.push_str(fn_args);
                        }
                    }
                }

                if let Some(content) = delta["content"].as_str() {
                    if !content.is_empty() {
                        if let Ok(mut slot) = state.process.lock() {
                            slot.last_active = Instant::now();
                        }
                        let clean_delta = sanitizer.push(content);
                        if !clean_delta.is_empty() {
                            assistant_text.push_str(&clean_delta);
                            let _ = app.emit(
                                "chat-stream",
                                ChatStreamPayload {
                                    request_id: request_id.clone(),
                                    delta: clean_delta,
                                    done: false,
                                    error: None,
                                },
                            );
                        }
                    }
                }
            }
        }

        let tail = sanitizer.flush();
        if !tail.is_empty() {
            assistant_text.push_str(&tail);
            let _ = app.emit(
                "chat-stream",
                ChatStreamPayload {
                    request_id: request_id.clone(),
                    delta: tail,
                    done: false,
                    error: None,
                },
            );
        }

        if tool_calls_map.is_empty() {
            let _ = app.emit(
                "chat-stream",
                ChatStreamPayload {
                    request_id,
                    delta: String::new(),
                    done: true,
                    error: None,
                },
            );
            return Ok(());
        }

        let mut assistant_tool_calls = Vec::with_capacity(tool_calls_map.len());
        let mut resolved_calls = Vec::with_capacity(tool_calls_map.len());

        for (idx, accum) in tool_calls_map {
            if accum.name.is_empty() {
                continue;
            }
            let unique_id = format!("call_r{round}_i{idx}");
            let cleaned_args_str = accum.arguments.replace("<|\"|>", "");
            let parsed_args: serde_json::Value = serde_json::from_str(&cleaned_args_str)
                .unwrap_or_else(|_| serde_json::json!({}));

            assistant_tool_calls.push(serde_json::json!({
                "id": unique_id,
                "type": "function",
                "function": {
                    "name": accum.name,
                    "arguments": parsed_args.to_string()
                }
            }));
            resolved_calls.push((unique_id, accum.name, parsed_args));
        }

        if resolved_calls.is_empty() {
            let _ = app.emit(
                "chat-stream",
                ChatStreamPayload {
                    request_id,
                    delta: String::new(),
                    done: true,
                    error: None,
                },
            );
            return Ok(());
        }

        api_messages.push(serde_json::json!({
            "role": "assistant",
            "content": assistant_text,
            "tool_calls": assistant_tool_calls
        }));

        let mut pending_visual_pages: Vec<String> = Vec::new();

        for (call_id, fn_name, args_val) in resolved_calls {
            if screen_tools::is_screen_tool(&fn_name) {
                let _ = app.emit(
                    "chat-tool-activity",
                    ToolActivityPayload {
                        request_id: request_id.clone(),
                        step_id: call_id.clone(),
                        label: screen_tools::running_label(&fn_name, &args_val),
                        status: "running".into(),
                    },
                );

                let outcome = match screen_session.as_mut() {
                    Some(session) => {
                        screen_tools::execute(&app, &state, session, &fn_name, &args_val).await
                    }
                    None => screen_tools::unavailable_outcome(),
                };

                let _ = app.emit(
                    "chat-tool-activity",
                    ToolActivityPayload {
                        request_id: request_id.clone(),
                        step_id: call_id.clone(),
                        label: outcome.label,
                        status: "done".into(),
                    },
                );
                // The new result carries the current list of controls; older lists are stale.
                screen_tools::forget_old_controls(&mut api_messages);
                api_messages.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": fn_name,
                    "content": outcome.output
                }));
                continue;
            }

            let _ = app.emit(
                "chat-tool-activity",
                ToolActivityPayload {
                    request_id: request_id.clone(),
                    step_id: call_id.clone(),
                    label: tools::friendly_tool_label(&fn_name, &args_val, false),
                    status: "running".into(),
                },
            );

            let (tool_output, visual_followup_b64) =
                tools::execute_tool(&app, &state, &thread_id, &fn_name, &args_val).await;

            if fn_name == "index_local_document" && tool_output.contains("\"status\":\"indexed\"") {
                has_indexed_docs = true;
            }

            if vision_ready {
                if let Some(jpeg_data_url) = visual_followup_b64 {
                    pending_visual_pages.push(jpeg_data_url);
                }
            }

            let _ = app.emit(
                "chat-tool-activity",
                ToolActivityPayload {
                    request_id: request_id.clone(),
                    step_id: call_id.clone(),
                    label: tools::friendly_tool_label(&fn_name, &args_val, true),
                    status: "done".into(),
                },
            );

            api_messages.push(serde_json::json!({
                "role": "tool",
                "tool_call_id": call_id,
                "name": fn_name,
                "content": tool_output
            }));
        }

        if !pending_visual_pages.is_empty() {
            let mut parts: Vec<serde_json::Value> = pending_visual_pages
                .into_iter()
                .map(|url| {
                    serde_json::json!({
                        "type": "image_url",
                        "image_url": { "url": url }
                    })
                })
                .collect();
            parts.push(serde_json::json!({
                "type": "text",
                "text": "Here is the rendered visual image of the requested document page(s). Analyze any charts, diagrams, figures, or visual tables shown above."
            }));
            api_messages.push(serde_json::json!({
                "role": "user",
                "content": parts
            }));
        }
    }

    let _ = app.emit(
        "chat-stream",
        ChatStreamPayload {
            request_id,
            delta: String::new(),
            done: true,
            error: None,
        },
    );
    Ok(())
}

pub fn kill_sidecar_sync(app: &AppHandle) {
    if let Some(state) = app.try_state::<AppState>() {
        state.shutting_down.store(true, Ordering::SeqCst);
        voice::stop_all_voice_sync();
        whisper::stop_engine();
        state.download_cancel.store(true, Ordering::SeqCst);
        state.chat_cancel.store(true, Ordering::SeqCst);
        if let Ok(mut slot) = state.process.lock() {
            slot.ready = false;
            if let Some(child) = slot.child.take() {
                let _ = child.kill();
            }
        }
        if let Ok(mut slot) = state.embed_process.lock() {
            slot.ready = false;
            if let Some(child) = slot.child.take() {
                let _ = child.kill();
            }
        }
    }
}

const QUICK_BAR_LABEL: &str = "quick-bar";
const QUICK_BAR_WIDTH: f64 = 640.0;
const QUICK_BAR_COMPACT_HEIGHT: f64 = 170.0;
const SCREEN_OVERLAY_LABEL: &str = "screen-overlay";

#[cfg(target_os = "macos")]
extern "C" {
    fn macos_configure_floating_window(ns_window_ptr: *mut std::ffi::c_void);
    fn macos_show_floating_window(ns_window_ptr: *mut std::ffi::c_void);
    fn macos_configure_overlay_window(ns_window_ptr: *mut std::ffi::c_void);
    fn macos_show_overlay_window(
        ns_window_ptr: *mut std::ffi::c_void,
        logical_x: f64,
        logical_y: f64,
        logical_w: f64,
        logical_h: f64,
    );
    fn macos_hide_overlay_window(ns_window_ptr: *mut std::ffi::c_void);
}

fn create_quick_bar_window(app: &AppHandle) -> Result<WebviewWindow, String> {
    if let Some(existing) = app.get_webview_window(QUICK_BAR_LABEL) {
        return Ok(existing);
    }

    let win = WebviewWindowBuilder::new(
        app,
        QUICK_BAR_LABEL,
        WebviewUrl::App("index.html".into()),
    )
    .title("Local Desk Quick Bar")
    .inner_size(QUICK_BAR_WIDTH, QUICK_BAR_COMPACT_HEIGHT)
    .resizable(false)
    .decorations(false)
    .transparent(true)
    .always_on_top(true)
    .skip_taskbar(true)
    .visible(false)
    .visible_on_all_workspaces(true)
    .build()
    .map_err(|e| format!("Failed creating floating quick bar: {e}"))?;

    #[cfg(target_os = "macos")]
    if let Ok(ns_win) = win.ns_window() {
        unsafe {
            macos_configure_floating_window(ns_win);
        }
    }

    let win_for_close = win.clone();
    win.on_window_event(move |event| {
        if let WindowEvent::CloseRequested { api, .. } = event {
            api.prevent_close();
            voice::stop_voice_for_window_sync(QUICK_BAR_LABEL);
            let _ = win_for_close.hide();
        }
    });

    Ok(win)
}

fn position_on_active_monitor(app: &AppHandle, win: &WebviewWindow) {
    let cursor = app.cursor_position().ok();
    let monitors = app.available_monitors().unwrap_or_default();

    let target_monitor = cursor
        .and_then(|pos| {
            monitors.iter().find(|m| {
                let mp = m.position();
                let ms = m.size();
                let x = pos.x;
                let y = pos.y;
                x >= mp.x as f64
                    && x < (mp.x + ms.width as i32) as f64
                    && y >= mp.y as f64
                    && y < (mp.y + ms.height as i32) as f64
            })
        })
        .cloned()
        .or_else(|| app.primary_monitor().ok().flatten());

    if let Some(mon) = target_monitor {
        let mp = mon.position();
        let ms = mon.size();
        let scale = mon.scale_factor();
        let win_phys_w = (QUICK_BAR_WIDTH * scale).round() as i32;

        let x = mp.x + ((ms.width as i32 - win_phys_w) / 2).max(0);
        let y = mp.y + ((ms.height as f64) * 0.16).round() as i32;
        let _ = win.set_position(Position::Physical(PhysicalPosition::new(x, y)));
    }
}

fn show_and_focus_quick_bar(app: &AppHandle, win: &WebviewWindow, payload: QuickBarShownPayload) {
    position_on_active_monitor(app, win);
    let _ = win.show();

    #[cfg(target_os = "macos")]
    if let Ok(ns_win) = win.ns_window() {
        unsafe {
            macos_show_floating_window(ns_win);
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = win.set_focus();
    }

    let _ = win.emit("quick-bar-shown", payload);
}

fn toggle_quick_bar(app: &AppHandle) {
    let main_is_fullscreen = app
        .get_webview_window("main")
        .and_then(|main| main.is_fullscreen().ok())
        .unwrap_or(false);
    if main_is_fullscreen {
        if let Some(win) = app.get_webview_window(QUICK_BAR_LABEL) {
            voice::stop_voice_for_window_sync(QUICK_BAR_LABEL);
            let _ = win.hide();
        }
        return;
    }

    let Ok(win) = create_quick_bar_window(app) else {
        return;
    };

    if win.is_visible().unwrap_or(false) {
        voice::stop_voice_for_window_sync(QUICK_BAR_LABEL);
        let _ = win.hide();
        return;
    }

    let see_screen_active = app
        .try_state::<AppState>()
        .map(|s| s.quick_bar_see_screen.load(Ordering::SeqCst))
        .unwrap_or(false);

    if !see_screen_active {
        show_and_focus_quick_bar(app, &win, QuickBarShownPayload::default());
        return;
    }

    let Some(state) = app.try_state::<AppState>() else {
        show_and_focus_quick_bar(app, &win, QuickBarShownPayload::default());
        return;
    };

    if state
        .quick_bar_opening
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }

    let opening_flag = state.quick_bar_opening.clone();
    let app_handle = app.clone();

    tauri::async_runtime::spawn(async move {
        let _reset = AtomicResetGuard(opening_flag);

        let perms = screen::check_screen_permissions(Some(false)).await.ok();
        let payload = if perms.as_ref().map(|p| !p.screen_recording).unwrap_or(false) {
            QuickBarShownPayload {
                capture: None,
                permission_missing: true,
                error: None,
            }
        } else {
            match screen::capture_active_screen(app_handle.clone(), Some(true)).await {
                Ok(capture) => QuickBarShownPayload {
                    capture: Some(capture),
                    permission_missing: false,
                    error: None,
                },
                Err(err) => {
                    let is_perm = err.to_lowercase().contains("permission");
                    QuickBarShownPayload {
                        capture: None,
                        permission_missing: is_perm,
                        error: if is_perm { None } else { Some(err) },
                    }
                }
            }
        };

        let app_for_ui = app_handle.clone();
        let _ = app_handle.run_on_main_thread(move || {
            if let Some(w) = app_for_ui.get_webview_window(QUICK_BAR_LABEL) {
                show_and_focus_quick_bar(&app_for_ui, &w, payload);
            }
        });
    });
}

#[tauri::command]
fn set_quick_bar_see_screen(state: State<'_, AppState>, enabled: bool) {
    state.quick_bar_see_screen.store(enabled, Ordering::SeqCst);
}

#[tauri::command]
async fn hide_quick_bar(app: AppHandle) -> Result<(), String> {
    if let Some(win) = app.get_webview_window(QUICK_BAR_LABEL) {
        voice::stop_voice_for_window_sync(QUICK_BAR_LABEL);
        let _ = win.hide();
    }
    Ok(())
}

#[tauri::command]
async fn open_main_window(app: AppHandle, thread_id: Option<String>) -> Result<(), String> {
    if let Some(qb) = app.get_webview_window(QUICK_BAR_LABEL) {
        voice::stop_voice_for_window_sync(QUICK_BAR_LABEL);
        let _ = qb.hide();
    }
    if let Some(main_win) = app.get_webview_window("main") {
        let _ = main_win.unminimize();
        let _ = main_win.show();
        let _ = main_win.set_focus();
        if let Some(tid) = thread_id {
            let _ = main_win.emit("open-thread-in-main", tid);
        }
    }
    Ok(())
}

#[tauri::command]
fn get_hotkey_label() -> String {
    #[cfg(target_os = "macos")]
    {
        "⌥ Space".into()
    }
    #[cfg(not(target_os = "macos"))]
    {
        "Ctrl+Shift+Space".into()
    }
}

fn create_screen_overlay_window(app: &AppHandle) -> Result<WebviewWindow, String> {
    if let Some(existing) = app.get_webview_window(SCREEN_OVERLAY_LABEL) {
        return Ok(existing);
    }

    let win = WebviewWindowBuilder::new(
        app,
        SCREEN_OVERLAY_LABEL,
        WebviewUrl::App("index.html".into()),
    )
    .title("Local Desk Screen Overlay")
    .inner_size(800.0, 600.0)
    .resizable(false)
    .decorations(false)
    .transparent(true)
    .shadow(false)
    .always_on_top(true)
    .visible_on_all_workspaces(true)
    .skip_taskbar(true)
    .focusable(false)
    .visible(false)
    .build()
    .map_err(|e| format!("Failed creating screen-overlay window: {e}"))?;

    let _ = win.set_ignore_cursor_events(true);

    #[cfg(target_os = "macos")]
    if let Ok(ns_win) = win.ns_window() {
        unsafe {
            macos_configure_overlay_window(ns_win);
        }
    }

    let win_for_close = win.clone();
    win.on_window_event(move |event| {
        if let WindowEvent::CloseRequested { api, .. } = event {
            api.prevent_close();
            let _ = win_for_close.hide();
        }
    });

    Ok(win)
}

#[cfg(not(target_os = "macos"))]
fn resolve_physical_monitor_rect(
    app: &AppHandle,
    bounds: &screen::MonitorLogicalBounds,
) -> (i32, i32, u32, u32) {
    let target_cx = bounds.x + bounds.width * 0.5;
    let target_cy = bounds.y + bounds.height * 0.5;

    if let Ok(monitors) = app.available_monitors() {
        let mut best: Option<(f64, tauri::Monitor)> = None;
        for m in monitors {
            let scale = if m.scale_factor().is_finite() && m.scale_factor() > 0.0 {
                m.scale_factor()
            } else {
                1.0
            };
            let mp = m.position();
            let ms = m.size();
            let mcx = (mp.x as f64) / scale + ((ms.width as f64) / scale) * 0.5;
            let mcy = (mp.y as f64) / scale + ((ms.height as f64) / scale) * 0.5;
            let dist = (mcx - target_cx).hypot(mcy - target_cy);
            if best.as_ref().map(|(d, _)| dist < *d).unwrap_or(true) {
                best = Some((dist, m));
            }
        }
        if let Some((dist, matched)) = best {
            if dist < 200.0 {
                let mp = matched.position();
                let ms = matched.size();
                return (mp.x, mp.y, ms.width.max(1), ms.height.max(1));
            }
        }
    }

    let scale = if bounds.scale_factor.is_finite() && bounds.scale_factor > 0.0 {
        bounds.scale_factor
    } else {
        1.0
    };
    let px = (bounds.x * scale).round() as i32;
    let py = (bounds.y * scale).round() as i32;
    let pw = ((bounds.width * scale).round().max(1.0)) as u32;
    let ph = ((bounds.height * scale).round().max(1.0)) as u32;
    (px, py, pw, ph)
}

pub fn present_overlay_target(
    app: &AppHandle,
    state: &AppState,
    monitor_bounds: Option<screen::MonitorLogicalBounds>,
    rect: Option<accessibility::LogicalRect>,
    label: Option<String>,
    step_text: Option<String>,
    style: Option<String>,
) -> Result<(), String> {
    let resolved_bounds = match monitor_bounds {
        Some(b) if b.width > 1.0 && b.height > 1.0 => b,
        _ => screen::resolve_active_monitor_bounds(app)?.logical,
    };

    let payload = OverlayTargetPayload {
        monitor_bounds: resolved_bounds.clone(),
        rect,
        label: label.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
        step_text: step_text
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
        style: style
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "guide".into()),
        updated_at_ms: chrono::Utc::now().timestamp_millis(),
    };

    if let Ok(mut slot) = state.overlay_target.lock() {
        *slot = Some(payload.clone());
    }

    let win = create_screen_overlay_window(app)?;
    let _ = win.set_ignore_cursor_events(true);

    #[cfg(target_os = "macos")]
    {
        if let Ok(ns_win) = win.ns_window() {
            unsafe {
                macos_show_overlay_window(
                    ns_win,
                    resolved_bounds.x,
                    resolved_bounds.y,
                    resolved_bounds.width,
                    resolved_bounds.height,
                );
            }
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        let (px, py, pw, ph) = resolve_physical_monitor_rect(app, &resolved_bounds);
        let _ = win.set_position(Position::Physical(PhysicalPosition::new(px, py)));
        let _ = win.set_size(tauri::Size::Physical(tauri::PhysicalSize::new(pw, ph)));
        let _ = win.set_position(Position::Physical(PhysicalPosition::new(px, py)));
        let _ = win.show();
        let _ = win.set_ignore_cursor_events(true);
    }

    let _ = win.emit("screen-overlay-update", &payload);
    Ok(())
}

pub fn hide_and_clear_overlay(app: &AppHandle, state: &AppState) {
    if let Ok(mut slot) = state.overlay_target.lock() {
        *slot = None;
    }
    if let Some(win) = app.get_webview_window(SCREEN_OVERLAY_LABEL) {
        let _ = win.emit("screen-overlay-clear", ());
        #[cfg(target_os = "macos")]
        if let Ok(ns_win) = win.ns_window() {
            unsafe {
                macos_hide_overlay_window(ns_win);
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = win.hide();
        }
    }
}

#[tauri::command]
async fn show_overlay_target(
    app: AppHandle,
    state: State<'_, AppState>,
    monitor_bounds: Option<screen::MonitorLogicalBounds>,
    rect: Option<accessibility::LogicalRect>,
    label: Option<String>,
    step_text: Option<String>,
    style: Option<String>,
) -> Result<(), String> {
    present_overlay_target(&app, &state, monitor_bounds, rect, label, step_text, style)
}

#[tauri::command]
async fn clear_overlay(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    hide_and_clear_overlay(&app, &state);
    Ok(())
}

#[tauri::command]
fn get_overlay_state(state: State<'_, AppState>) -> Option<OverlayTargetPayload> {
    state.overlay_target.lock().ok().and_then(|s| s.clone())
}

pub fn build_app() -> tauri::App {
    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .user_agent("LocalDesk/0.9.0")
        .build()
        .expect("Failed to construct HTTP client");

    let process = Arc::new(StdMutex::new(ProcessSlot::new()));
    let embed_process = Arc::new(StdMutex::new(ProcessSlot::new()));
    let active_streams = Arc::new(AtomicUsize::new(0));
    let active_embeddings = Arc::new(AtomicUsize::new(0));
    let shutting_down = Arc::new(AtomicBool::new(false));

    let idle_process = process.clone();
    let idle_embed_process = embed_process.clone();
    let idle_streams = active_streams.clone();
    let idle_embeddings = active_embeddings.clone();
    let idle_shutting_down = shutting_down.clone();

    let app_state = AppState {
        process,
        embed_process,
        start_lock: Arc::new(AsyncMutex::new(())),
        embed_start_lock: Arc::new(AsyncMutex::new(())),
        embed_request_lock: Arc::new(AsyncMutex::new(())),
        rag_cache: Arc::new(RwLock::new(HashMap::new())),
        is_downloading: Arc::new(AtomicBool::new(false)),
        download_cancel: Arc::new(AtomicBool::new(false)),
        chat_cancel: Arc::new(AtomicBool::new(false)),
        active_streams,
        active_embeddings,
        quick_bar_see_screen: Arc::new(AtomicBool::new(false)),
        quick_bar_opening: Arc::new(AtomicBool::new(false)),
        overlay_target: Arc::new(StdMutex::new(None)),
        shutting_down,
        http,
    };

    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_shell::init())
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app, _shortcut, event| {
                    if event.state() == ShortcutState::Pressed {
                        toggle_quick_bar(app);
                    }
                })
                .build(),
        )
        .manage(app_state)
        .setup(move |app| {
            let _ = create_quick_bar_window(app.handle());
            voice::init_voice_bridge(app.handle());
            let _ = create_screen_overlay_window(app.handle());
            #[cfg(target_os = "macos")]
            let hotkey = Shortcut::new(Some(Modifiers::ALT), Code::Space);
            #[cfg(not(target_os = "macos"))]
            let hotkey = Shortcut::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::Space);

            if let Err(err) = app.global_shortcut().register(hotkey) {
                eprintln!("Could not register global hotkey: {err}");
            }
            let boot_handle = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                let state = boot_handle.state::<AppState>();
                if let Ok(profile) = resolve_profile(&boot_handle, &state.http).await {
                    if let Ok(true) = is_profile_ready(&boot_handle, &profile).await {
                        let _ = start_sidecar_and_wait(&boot_handle, &state, &profile).await;
                    }
                }
            });

            let idle_handle = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                loop {
                    tokio::time::sleep(Duration::from_secs(20)).await;
                    if idle_shutting_down.load(Ordering::SeqCst) {
                        break;
                    }

                    if idle_embeddings.load(Ordering::SeqCst) == 0 {
                        if let Ok(mut emb) = idle_embed_process.lock() {
                            if emb.child.is_some()
                                && emb.ready
                                && emb.last_active.elapsed()
                                    > Duration::from_secs(EMBED_IDLE_UNLOAD_SECS)
                            {
                                emb.ready = false;
                                if let Some(child) = emb.child.take() {
                                    let _ = child.kill();
                                }
                            }
                        }
                    }

                    if idle_streams.load(Ordering::SeqCst) > 0 {
                        continue;
                    }
                    let should_unload = {
                        if let Ok(mut slot) = idle_process.lock() {
                            if slot.child.is_some()
                                && slot.ready
                                && slot.last_active.elapsed()
                                    > Duration::from_secs(IDLE_UNLOAD_SECS)
                            {
                                slot.ready = false;
                                if let Some(child) = slot.child.take() {
                                    let _ = child.kill();
                                }
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    };
                    if should_unload {
                        emit_sidecar_status(&idle_handle, "sleeping", None);
                    }
                }
            });

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_initial_state,
            download_model,
            cancel_download,
            ensure_sidecar_running,
            send_chat_stream,
            stop_chat_stream,
            clear_chat_memory,
            get_searxng_url,
            set_searxng_url,
            ingest_document_bytes,
            ingest_document_paths,
            list_thread_documents,
            list_thread_attachments,
            remove_thread_document,
            list_chat_threads,
            load_chat_thread,
            save_chat_thread,
            rename_chat_thread,
            delete_chat_thread,
            hide_quick_bar,
            open_main_window,
            get_hotkey_label,
            set_quick_bar_see_screen,
            show_overlay_target,
            clear_overlay,
            get_overlay_state,
            screen::check_screen_permissions,
            screen::open_screen_permission_settings,
            screen::capture_active_screen,
            screen::capture_set_of_mark,
            accessibility::inspect_active_ui,
            accessibility::activate_screen_element,
            voice::check_voice_status,
            voice::open_voice_permission_settings,
            voice::start_voice_listening,
            voice::stop_voice_listening,
            voice::cancel_voice_listening,
            voice::speak_text,
            voice::stop_speaking,
            whisper::download_speech_model,
            whisper::cancel_speech_model_download,
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
}
