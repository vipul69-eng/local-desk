use chrono::Utc;
use serde::{Deserialize, Deserializer, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use tauri::{AppHandle, Manager};
use tokio::fs;

/// Numbers the temporary files of conversation saves (see write_thread_atomic).
static SAVE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct StoredToolStep {
    pub step_id: String,
    pub label: String,
    pub status: String,
}

/// Reads a flag that may be missing, `null` or a boolean. Older files have no flags at all,
/// and a `null` must not make a whole conversation fail to load.
pub(crate) fn flag_or_false<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<bool>::deserialize(deserializer)?.unwrap_or(false))
}

fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct StoredChatMessage {
    pub id: String,
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub tool_steps: Option<Vec<StoredToolStep>>,
    /// The user cut this reply off; its text is partial.
    #[serde(default, deserialize_with = "flag_or_false", skip_serializing_if = "is_false")]
    pub interrupted: bool,
    /// No reply came because the request failed.
    #[serde(default, deserialize_with = "flag_or_false", skip_serializing_if = "is_false")]
    pub failed: bool,
    /// Written by the app itself after it handled a screen command, not by the model. Kept so a
    /// conversation continued in the main window still leaves it out of what the model reads.
    #[serde(default, deserialize_with = "flag_or_false", skip_serializing_if = "is_false")]
    pub local_action: bool,
    /// The app that was on screen when the user asked this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_app: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct StoredChatThread {
    pub id: String,
    pub title: String,
    pub created_at: i64,
    pub updated_at: i64,
    pub messages: Vec<StoredChatMessage>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ChatThreadSummary {
    pub id: String,
    pub title: String,
    pub preview: String,
    pub updated_at: i64,
    pub message_count: usize,
    pub has_documents: bool,
}

fn validate_thread_id(id: &str) -> Result<(), String> {
    let trimmed = id.trim();
    if trimmed.is_empty() || trimmed.len() > 80 {
        return Err("Invalid conversation identifier.".into());
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err("Invalid characters in conversation identifier.".into());
    }
    Ok(())
}

fn chats_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("Could not resolve app data directory: {e}"))?;
    Ok(base.join("chats"))
}

fn thread_path(dir: &Path, thread_id: &str) -> PathBuf {
    dir.join(format!("{thread_id}.json"))
}

fn truncate_words(input: &str, max_chars: usize) -> String {
    let collapsed = input
        .chars()
        .filter(|&c| !matches!(c, '#' | '*' | '`' | '>' | '_'))
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    if collapsed.chars().count() <= max_chars {
        return collapsed;
    }

    let mut cut: String = collapsed.chars().take(max_chars).collect();
    if let Some(last_space) = cut.rfind(' ') {
        if last_space > max_chars / 2 {
            cut.truncate(last_space);
        }
    }
    format!("{}…", cut.trim_end())
}

fn derive_title(messages: &[StoredChatMessage]) -> String {
    messages
        .iter()
        .find(|m| m.role == "user" && !m.content.trim().is_empty())
        .map(|m| {
            let first_line = m.content.lines().find(|l| !l.trim().is_empty()).unwrap_or(&m.content);
            let t = truncate_words(first_line, 42);
            if t.is_empty() {
                "New Chat".to_string()
            } else {
                t
            }
        })
        .unwrap_or_else(|| "New Chat".to_string())
}

fn derive_preview(messages: &[StoredChatMessage]) -> String {
    messages
        .iter()
        .rev()
        .find(|m| !m.content.trim().is_empty())
        .map(|m| truncate_words(&m.content, 68))
        .unwrap_or_default()
}

async fn to_summary(
    app: &AppHandle,
    thread: &StoredChatThread,
) -> Result<ChatThreadSummary, String> {
    Ok(ChatThreadSummary {
        id: thread.id.clone(),
        title: thread.title.clone(),
        preview: derive_preview(&thread.messages),
        updated_at: thread.updated_at,
        message_count: thread.messages.len(),
        has_documents: crate::rag::thread_has_attachments(app, &thread.id).await?,
    })
}

async fn write_thread_atomic(dir: &Path, thread: &StoredChatThread) -> Result<(), String> {
    fs::create_dir_all(dir)
        .await
        .map_err(|e| format!("Failed creating chats directory: {e}"))?;
    let final_path = thread_path(dir, &thread.id);
    // Each save writes its own temporary file: two saves of one conversation can overlap
    // (the quick bar handing off while the main window saves), and a shared name would let one
    // rename the other's half-written file.
    let save_no = SAVE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!("{}.json.{save_no}.tmp", thread.id));

    let payload = serde_json::to_string_pretty(thread)
        .map_err(|e| format!("Failed serializing conversation: {e}"))?;
    fs::write(&tmp_path, payload)
        .await
        .map_err(|e| format!("Failed writing conversation file: {e}"))?;
    if let Err(e) = fs::rename(&tmp_path, &final_path).await {
        let _ = fs::remove_file(&tmp_path).await;
        return Err(format!("Failed finalizing conversation save: {e}"));
    }
    Ok(())
}

pub async fn list_threads(app: &AppHandle) -> Result<Vec<ChatThreadSummary>, String> {
    let dir = chats_dir(app)?;
    if !dir.exists() {
        return Ok(Vec::new());
    }

    let mut entries = fs::read_dir(&dir)
        .await
        .map_err(|e| format!("Failed reading saved chats: {e}"))?;
    let mut summaries = Vec::new();

    while let Ok(Some(entry)) = entries.next_entry().await {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        if let Ok(raw) = fs::read_to_string(&path).await {
            if let Ok(thread) = serde_json::from_str::<StoredChatThread>(&raw) {
                if !thread.messages.is_empty() {
                    summaries.push(to_summary(app, &thread).await?);
                }
            }
        }
    }

    summaries.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    Ok(summaries)
}

pub async fn load_thread(app: &AppHandle, thread_id: &str) -> Result<StoredChatThread, String> {
    validate_thread_id(thread_id)?;
    let path = thread_path(&chats_dir(app)?, thread_id);
    let raw = fs::read_to_string(&path)
        .await
        .map_err(|e| format!("Could not open saved conversation: {e}"))?;
    serde_json::from_str::<StoredChatThread>(&raw)
        .map_err(|e| format!("Saved conversation file is corrupted: {e}"))
}

pub async fn save_thread(
    app: &AppHandle,
    mut thread: StoredChatThread,
) -> Result<ChatThreadSummary, String> {
    validate_thread_id(&thread.id)?;
    let now_ms = Utc::now().timestamp_millis();
    if thread.created_at <= 0 {
        thread.created_at = now_ms;
    }
    thread.updated_at = now_ms;

    if thread.title.trim().is_empty() || thread.title.trim() == "New Chat" {
        thread.title = derive_title(&thread.messages);
    }

    // Avoid writing empty 0-message files to disk
    if !thread.messages.is_empty() {
        let dir = chats_dir(app)?;
        write_thread_atomic(&dir, &thread).await?;
    }

    to_summary(app, &thread).await
}

pub async fn rename_thread(
    app: &AppHandle,
    thread_id: &str,
    new_title: &str,
) -> Result<ChatThreadSummary, String> {
    validate_thread_id(thread_id)?;
    let clean_title = new_title.trim();
    if clean_title.is_empty() {
        return Err("Conversation title cannot be empty.".into());
    }

    let dir = chats_dir(app)?;
    let mut thread = load_thread(app, thread_id).await?;
    thread.title = clean_title.chars().take(80).collect();
    thread.updated_at = Utc::now().timestamp_millis();
    write_thread_atomic(&dir, &thread).await?;
    to_summary(app, &thread).await
}

pub async fn delete_thread(app: &AppHandle, thread_id: &str) -> Result<(), String> {
    validate_thread_id(thread_id)?;
    let path = thread_path(&chats_dir(app)?, thread_id);
    if path.exists() {
        fs::remove_file(&path)
            .await
            .map_err(|e| format!("Could not delete conversation: {e}"))?;
    }
    Ok(())
}
