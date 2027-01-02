use chrono::Utc;
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, OnceLock};
use tauri::{AppHandle, Manager};
use tokio::fs;

/// Numbers the temporary files of conversation saves (see write_thread_atomic).
static SAVE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Format of saved conversation files. Files without the field are version 1. A file from a
/// newer version of the app is left alone (not listed, not moved) rather than treated as damaged.
pub const THREAD_SCHEMA_VERSION: u32 = 1;

fn default_schema_version() -> u32 {
    1
}

/// Folder (inside `chats`) where files that can't be read are moved, so they are never
/// overwritten and can still be recovered.
const UNREADABLE_DIR: &str = "unreadable";

/// Writes `bytes` and flushes them to disk before returning, so a rename that follows never
/// leaves an empty or partial file after a crash or power loss.
pub(crate) async fn write_synced(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use tokio::io::AsyncWriteExt;
    let mut file = fs::File::create(path).await?;
    file.write_all(bytes).await?;
    file.sync_all().await
}

/// Makes a finished rename durable (best effort; only meaningful on Unix).
pub(crate) async fn sync_dir(dir: &Path) {
    #[cfg(unix)]
    if let Ok(d) = fs::File::open(dir).await {
        let _ = d.sync_all().await;
    }
    #[cfg(not(unix))]
    let _ = dir;
}

/// One lock per conversation: every write (save, rename, delete) of a conversation holds it
/// from reading the revision on disk to finishing the write, whichever window asked.
fn thread_lock(thread_id: &str) -> Arc<tokio::sync::Mutex<()>> {
    static LOCKS: OnceLock<StdMutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>> =
        OnceLock::new();
    let mut locks = LOCKS
        .get_or_init(|| StdMutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // Drop the locks nobody holds or waits for, so the map stays small.
    locks.retain(|id, lock| id == thread_id || Arc::strong_count(lock) > 1);
    locks
        .entry(thread_id.to_string())
        .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
        .clone()
}

/// Returned when a save was based on an older copy of the conversation than the one on disk.
pub const SAVE_CONFLICT: &str =
    "[save_conflict] This conversation was changed in another window. Reload it and try again.";

/// The revision of the saved conversation: 0 when there is no file (never saved, or deleted),
/// `None` when the file cannot be read, so a damaged file never blocks saving.
async fn stored_revision(dir: &Path, thread_id: &str) -> Option<u64> {
    #[derive(Deserialize)]
    struct RevisionOnly {
        #[serde(default)]
        revision: u64,
    }
    match fs::read_to_string(thread_path(dir, thread_id)).await {
        Ok(raw) => serde_json::from_str::<RevisionOnly>(&raw)
            .ok()
            .map(|r| r.revision),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(0),
        Err(_) => None,
    }
}

/// The revision the next write gets, or a conflict when `expected` (the revision the caller's
/// copy was based on) is not the one on disk. `None` for `expected` writes unconditionally.
fn next_revision(stored: Option<u64>, expected: Option<u64>) -> Result<u64, String> {
    match (stored, expected) {
        (Some(stored), Some(expected)) if stored != expected => Err(SAVE_CONFLICT.to_string()),
        (Some(stored), _) => Ok(stored.saturating_add(1)),
        (None, expected) => Ok(expected.unwrap_or(0).saturating_add(1)),
    }
}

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
    /// The approval card of a terminal command, as the window shows it. Kept as the window sent
    /// it, so a reload shows the card (and its outcome) again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminal_confirmation: Option<serde_json::Value>,
    /// Files the assistant found for this reply, shown as chips.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub located_files: Option<serde_json::Value>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct StoredChatThread {
    pub id: String,
    pub title: String,
    pub created_at: i64,
    pub updated_at: i64,
    pub messages: Vec<StoredChatMessage>,
    /// Goes up by one with every write. A save names the revision it was based on, so a window
    /// holding an older copy cannot overwrite a newer one. Older files have none (0).
    #[serde(default)]
    pub revision: u64,
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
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
    pub revision: u64,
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

/// Never fails: a conversation already written must not be reported as a failed save just
/// because its attachment index could not be read.
async fn to_summary(app: &AppHandle, thread: &StoredChatThread) -> ChatThreadSummary {
    ChatThreadSummary {
        id: thread.id.clone(),
        title: thread.title.clone(),
        preview: derive_preview(&thread.messages),
        updated_at: thread.updated_at,
        message_count: thread.messages.len(),
        has_documents: crate::rag::thread_has_attachments(app, &thread.id)
            .await
            .unwrap_or(false),
        revision: thread.revision,
    }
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

    let mut stamped = thread.clone();
    stamped.schema_version = THREAD_SCHEMA_VERSION;
    let payload = serde_json::to_string_pretty(&stamped)
        .map_err(|e| format!("Failed serializing conversation: {e}"))?;
    if let Err(e) = write_synced(&tmp_path, payload.as_bytes()).await {
        let _ = fs::remove_file(&tmp_path).await;
        return Err(format!("Failed writing conversation file: {e}"));
    }
    if let Err(e) = fs::rename(&tmp_path, &final_path).await {
        let _ = fs::remove_file(&tmp_path).await;
        return Err(format!("Failed finalizing conversation save: {e}"));
    }
    sync_dir(dir).await;
    Ok(())
}

/// What `list_threads` found on disk: the readable conversations, plus the names of files that
/// couldn't be read and were moved to `chats/unreadable`.
#[derive(Serialize, Clone, Debug, Default)]
#[serde(rename_all = "camelCase")]
pub struct ThreadListing {
    pub threads: Vec<ChatThreadSummary>,
    pub unreadable: Vec<String>,
}

enum ThreadFile {
    Readable(StoredChatThread),
    /// Written by a newer version of the app; left where it is.
    Newer,
    Damaged,
}

fn classify_thread_file(raw: &str) -> ThreadFile {
    if let Ok(thread) = serde_json::from_str::<StoredChatThread>(raw) {
        return if thread.schema_version > THREAD_SCHEMA_VERSION {
            ThreadFile::Newer
        } else {
            ThreadFile::Readable(thread)
        };
    }
    let newer = serde_json::from_str::<serde_json::Value>(raw)
        .ok()
        .and_then(|v| v.get("schemaVersion").and_then(|s| s.as_u64()))
        .is_some_and(|v| v > THREAD_SCHEMA_VERSION as u64);
    if newer {
        ThreadFile::Newer
    } else {
        ThreadFile::Damaged
    }
}

/// Moves a damaged file into `chats/unreadable`, keeping its name (with a time stamp if taken).
async fn quarantine(dir: &Path, path: &Path) -> Option<String> {
    let name = path.file_name()?.to_string_lossy().into_owned();
    let target_dir = dir.join(UNREADABLE_DIR);
    fs::create_dir_all(&target_dir).await.ok()?;
    let mut target = target_dir.join(&name);
    if target.exists() {
        target = target_dir.join(format!("{}-{name}", Utc::now().timestamp_millis()));
    }
    fs::rename(path, &target).await.ok()?;
    Some(name)
}

pub async fn list_threads(app: &AppHandle) -> Result<ThreadListing, String> {
    let dir = chats_dir(app)?;
    if !dir.exists() {
        return Ok(ThreadListing::default());
    }

    let mut entries = fs::read_dir(&dir)
        .await
        .map_err(|e| format!("Failed reading saved chats: {e}"))?;
    let mut listing = ThreadListing::default();

    while let Ok(Some(entry)) = entries.next_entry().await {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        // A file that exists but can't be read right now (permissions, busy) is left alone.
        let Ok(raw) = fs::read_to_string(&path).await else {
            continue;
        };
        match classify_thread_file(&raw) {
            ThreadFile::Readable(thread) => {
                if !thread.messages.is_empty() {
                    listing.threads.push(to_summary(app, &thread).await);
                }
            }
            ThreadFile::Newer => {}
            ThreadFile::Damaged => {
                // Take the conversation's lock so a save in progress isn't mistaken for damage.
                let id = path.file_stem().map(|s| s.to_string_lossy().into_owned());
                let lock = id.as_deref().map(thread_lock);
                let _guard = match &lock {
                    Some(l) => Some(l.lock().await),
                    None => None,
                };
                let still_damaged = fs::read_to_string(&path)
                    .await
                    .map(|raw| matches!(classify_thread_file(&raw), ThreadFile::Damaged))
                    .unwrap_or(false);
                if still_damaged {
                    if let Some(name) = quarantine(&dir, &path).await {
                        listing.unreadable.push(name);
                    }
                }
            }
        }
    }

    listing.threads.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    Ok(listing)
}

pub async fn load_thread(app: &AppHandle, thread_id: &str) -> Result<StoredChatThread, String> {
    validate_thread_id(thread_id)?;
    let path = thread_path(&chats_dir(app)?, thread_id);
    let raw = fs::read_to_string(&path)
        .await
        .map_err(|_| "This conversation couldn't be opened.".to_string())?;
    match classify_thread_file(&raw) {
        ThreadFile::Readable(thread) => Ok(thread),
        ThreadFile::Newer => Err(
            "This conversation was saved by a newer version of Local Desk and can't be opened here."
                .into(),
        ),
        ThreadFile::Damaged => {
            Err("This conversation's file is damaged and couldn't be opened.".into())
        }
    }
}

/// Saves a conversation. `expected_revision` is the revision the caller's copy was based on
/// (0 for a conversation it created); a different revision on disk means another window wrote
/// it meanwhile, and the save is refused with `SAVE_CONFLICT` instead of overwriting that.
pub async fn save_thread(
    app: &AppHandle,
    mut thread: StoredChatThread,
    expected_revision: Option<u64>,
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

    let dir = chats_dir(app)?;
    let lock = thread_lock(&thread.id);
    let _guard = lock.lock().await;
    let stored = stored_revision(&dir, &thread.id).await;
    // Avoid writing empty 0-message files to disk
    if thread.messages.is_empty() {
        thread.revision = stored.unwrap_or(0);
    } else {
        thread.revision = next_revision(stored, expected_revision)?;
        write_thread_atomic(&dir, &thread).await?;
    }

    Ok(to_summary(app, &thread).await)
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
    let lock = thread_lock(thread_id);
    let _guard = lock.lock().await;
    let mut thread = load_thread(app, thread_id).await?;
    thread.title = clean_title.chars().take(80).collect();
    thread.updated_at = Utc::now().timestamp_millis();
    thread.revision += 1;
    write_thread_atomic(&dir, &thread).await?;
    Ok(to_summary(app, &thread).await)
}

pub async fn delete_thread(app: &AppHandle, thread_id: &str) -> Result<(), String> {
    validate_thread_id(thread_id)?;
    let path = thread_path(&chats_dir(app)?, thread_id);
    let lock = thread_lock(thread_id);
    let _guard = lock.lock().await;
    if path.exists() {
        fs::remove_file(&path)
            .await
            .map_err(|e| format!("Could not delete conversation: {e}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_save_based_on_an_old_copy_is_refused() {
        assert_eq!(next_revision(Some(0), Some(0)), Ok(1));
        assert_eq!(next_revision(Some(4), Some(4)), Ok(5));
        assert_eq!(next_revision(Some(5), Some(4)), Err(SAVE_CONFLICT.to_string()));
        // A deleted conversation is not written back by a window still holding it.
        assert_eq!(next_revision(Some(0), Some(3)), Err(SAVE_CONFLICT.to_string()));
        assert_eq!(next_revision(Some(7), None), Ok(8));
        // A damaged file never blocks saving.
        assert_eq!(next_revision(None, Some(2)), Ok(3));
        assert_eq!(next_revision(None, None), Ok(1));
    }

    #[test]
    fn approval_cards_and_found_files_survive_a_save() {
        let raw = r#"{
            "id": "t1", "title": "x", "createdAt": 1, "updatedAt": 2,
            "messages": [{
                "id": "m1", "role": "assistant", "content": "",
                "terminalConfirmation": {"confirmationId": "c1", "status": "pending", "command": "ls"},
                "locatedFiles": [{"path": "/tmp/a.txt", "name": "a.txt"}]
            }]
        }"#;
        let thread: StoredChatThread = serde_json::from_str(raw).unwrap();
        assert_eq!(thread.revision, 0, "older files have no revision");
        let saved = serde_json::to_value(&thread).unwrap();
        let msg = &saved["messages"][0];
        assert_eq!(msg["terminalConfirmation"]["confirmationId"], "c1");
        assert_eq!(msg["terminalConfirmation"]["status"], "pending");
        assert_eq!(msg["locatedFiles"][0]["path"], "/tmp/a.txt");
    }

    #[tokio::test]
    async fn revision_on_disk_is_read() {
        let dir = std::env::temp_dir().join(format!(
            "local-desk-threads-test-{}-{}",
            std::process::id(),
            SAVE_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).await.unwrap();
        assert_eq!(stored_revision(&dir, "t1").await, Some(0));
        fs::write(thread_path(&dir, "t1"), r#"{"id":"t1","revision":3}"#)
            .await
            .unwrap();
        assert_eq!(stored_revision(&dir, "t1").await, Some(3));
        fs::write(thread_path(&dir, "t1"), "{not json").await.unwrap();
        assert_eq!(stored_revision(&dir, "t1").await, None);
        let _ = fs::remove_dir_all(&dir).await;
    }

    #[test]
    fn damaged_and_newer_files_are_told_apart() {
        let ok = r#"{"id":"t","title":"x","createdAt":1,"updatedAt":2,"messages":[]}"#;
        match classify_thread_file(ok) {
            ThreadFile::Readable(t) => assert_eq!(t.schema_version, 1),
            _ => panic!("an old file without a version must still open"),
        }
        assert!(matches!(classify_thread_file("{not json"), ThreadFile::Damaged));
        assert!(matches!(
            classify_thread_file(r#"{"schemaVersion":99,"messages":"changed"}"#),
            ThreadFile::Newer
        ));
    }

    #[tokio::test]
    async fn damaged_file_is_moved_aside_not_deleted() {
        let dir = std::env::temp_dir().join(format!(
            "local-desk-quarantine-test-{}-{}",
            std::process::id(),
            SAVE_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).await.unwrap();
        let path = thread_path(&dir, "bad");
        fs::write(&path, "{not json").await.unwrap();
        assert_eq!(quarantine(&dir, &path).await.as_deref(), Some("bad.json"));
        assert!(!path.exists());
        let moved = dir.join(UNREADABLE_DIR).join("bad.json");
        assert_eq!(fs::read_to_string(&moved).await.unwrap(), "{not json");
        let _ = fs::remove_dir_all(&dir).await;
    }
}
