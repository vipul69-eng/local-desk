use chrono::Local;
use quick_xml::events::Event;
use quick_xml::Reader;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};
use tokio::fs;
use tokio::sync::RwLock;

/// Safe ceilings for 512-token BERT embedding models (`bge-small-en-v1.5`).
const CHUNK_MAX_CHARS: usize = 900;
const CHUNK_MAX_EST_TOKENS: usize = 340;
const CHUNK_OVERLAP_CHARS: usize = 150;
const EMBED_BATCH_SIZE: usize = 4;
const MAX_DOCUMENT_BYTES: u64 = 150 * 1024 * 1024; // 150 MB cap for slide/image-heavy PDFs
const BGE_QUERY_PREFIX: &str = "Represent this sentence for searching relevant passages: ";

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct IndexedDocument {
    pub doc_id: String,
    pub file_name: String,
    pub sha256: String,
    pub page_count: usize,
    pub chunk_count: usize,
    pub total_chars: usize,
    pub added_at: String,
    #[serde(default)]
    pub outline: Vec<String>,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ArchivedAttachment {
    #[serde(flatten)]
    pub document: IndexedDocument,
    pub path: String,
    pub indexed: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct DocumentChunk {
    pub doc_id: String,
    pub file_name: String,
    pub chunk_index: usize,
    pub page_number: Option<usize>,
    pub content: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
struct StoredIndexMeta {
    embedding_dim: usize,
    documents: Vec<IndexedDocument>,
    chunks: Vec<DocumentChunk>,
}

#[derive(Clone, Debug, Default)]
pub struct ThreadRagIndex {
    pub embedding_dim: usize,
    pub documents: Vec<IndexedDocument>,
    pub chunks: Vec<DocumentChunk>,
    pub vectors: Vec<f32>,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct RagProgressPayload {
    pub thread_id: String,
    pub file_name: String,
    pub stage: String, // "parsing" | "ocr" | "embedding" | "ready" | "error"
    pub completed_chunks: usize,
    pub total_chunks: usize,
    pub message: Option<String>,
}

#[derive(Clone, Debug)]
pub struct RetrievedPassage {
    pub file_name: String,
    pub page_number: Option<usize>,
    pub chunk_index: usize,
    pub score: f32,
    pub content: String,
    /// True when the embedding model was unavailable and only keyword matching was used.
    pub keyword_only: bool,
}

/// PDFs have real pages; everything else is split by length, so call those units "sections".
pub fn location_unit(file_name: &str) -> &'static str {
    if file_name.to_ascii_lowercase().ends_with(".pdf") {
        "page"
    } else {
        "section"
    }
}

const MAX_DOCX_XML_BYTES: u64 = 64 * 1024 * 1024;
const MAX_DOCX_IMAGE_BYTES: u64 = 15 * 1024 * 1024;

enum EmbedHttpError {
    Transport(String),
    ServerStatus(u16, String),
}

pub type RagCache = RwLock<HashMap<String, ThreadRagIndex>>;

// ---------------- 1. STORAGE PATHS & PERSISTENCE ----------------

/// Rejects (rather than rewrites) unsafe ids so two different chats can never share a folder.
fn validate_rag_thread_id(raw: &str) -> Result<&str, String> {
    if raw.is_empty()
        || raw.len() > 80
        || !raw
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err("Invalid conversation identifier.".into());
    }
    Ok(raw)
}

fn thread_rag_dir(app: &AppHandle, thread_id: &str) -> Result<PathBuf, String> {
    let id = validate_rag_thread_id(thread_id)?;
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("Could not resolve app local data directory: {e}"))?;
    Ok(base.join("rag").join(id))
}

const DAMAGED_INDEX_MESSAGE: &str = "The saved search index for this chat's documents is damaged. Remove the documents and attach them again to rebuild it.";

async fn load_or_init_thread_index(
    app: &AppHandle,
    cache: &RagCache,
    thread_id: &str,
) -> Result<ThreadRagIndex, String> {
    if let Some(existing) = cache.read().await.get(thread_id).cloned() {
        return Ok(existing);
    }

    let dir = thread_rag_dir(app, thread_id)?;
    let meta_path = dir.join("index.json");
    let vec_path = dir.join("vectors.f32");

    if !fs::try_exists(&meta_path).await.unwrap_or(false) {
        return Ok(ThreadRagIndex::default());
    }

    let meta_raw = fs::read_to_string(&meta_path)
        .await
        .map_err(|e| format!("Failed reading RAG metadata: {e}"))?;
    let meta: StoredIndexMeta =
        serde_json::from_str(&meta_raw).map_err(|_| DAMAGED_INDEX_MESSAGE.to_string())?;

    if meta.chunks.is_empty() {
        return Ok(ThreadRagIndex {
            documents: meta.documents,
            ..ThreadRagIndex::default()
        });
    }

    let vec_bytes = fs::read(&vec_path)
        .await
        .map_err(|_| DAMAGED_INDEX_MESSAGE.to_string())?;
    let mut vectors = Vec::with_capacity(vec_bytes.len() / 4);
    for chunk in vec_bytes.chunks_exact(4) {
        vectors.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    let expected_floats = meta.chunks.len().saturating_mul(meta.embedding_dim);
    if meta.embedding_dim == 0 || vectors.len() != expected_floats || vec_bytes.len() % 4 != 0 {
        return Err(DAMAGED_INDEX_MESSAGE.into());
    }

    let loaded = ThreadRagIndex {
        embedding_dim: meta.embedding_dim,
        documents: meta.documents,
        chunks: meta.chunks,
        vectors,
    };

    cache
        .write()
        .await
        .insert(thread_id.to_string(), loaded.clone());
    Ok(loaded)
}

async fn persist_thread_index(
    app: &AppHandle,
    cache: &RagCache,
    thread_id: &str,
    index: &ThreadRagIndex,
) -> Result<(), String> {
    let dir = thread_rag_dir(app, thread_id)?;
    fs::create_dir_all(&dir)
        .await
        .map_err(|e| format!("Failed creating RAG directory: {e}"))?;

    let meta = StoredIndexMeta {
        embedding_dim: index.embedding_dim,
        documents: index.documents.clone(),
        chunks: index.chunks.clone(),
    };
    let meta_json = serde_json::to_string(&meta).map_err(|e| e.to_string())?;

    let mut raw_vec = Vec::with_capacity(index.vectors.len() * 4);
    for &v in &index.vectors {
        raw_vec.extend_from_slice(&v.to_le_bytes());
    }

    let unique = format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let meta_tmp = dir.join(format!("index.json.{unique}.tmp"));
    let vec_tmp = dir.join(format!("vectors.f32.{unique}.tmp"));
    fs::write(&meta_tmp, meta_json)
        .await
        .map_err(|e| format!("Failed writing RAG metadata: {e}"))?;
    fs::write(&vec_tmp, raw_vec)
        .await
        .map_err(|e| format!("Failed writing RAG vectors: {e}"))?;

    fs::rename(&meta_tmp, dir.join("index.json"))
        .await
        .map_err(|e| e.to_string())?;
    fs::rename(&vec_tmp, dir.join("vectors.f32"))
        .await
        .map_err(|e| e.to_string())?;

    cache
        .write()
        .await
        .insert(thread_id.to_string(), index.clone());
    Ok(())
}

pub async fn list_documents(
    app: &AppHandle,
    cache: &RagCache,
    thread_id: &str,
) -> Result<Vec<IndexedDocument>, String> {
    let idx = load_or_init_thread_index(app, cache, thread_id).await?;
    Ok(idx.documents)
}

pub async fn thread_has_attachments(app: &AppHandle, thread_id: &str) -> Result<bool, String> {
    let dir = thread_rag_dir(app, thread_id)?;
    let catalog_raw = match fs::read_to_string(dir.join("attachments.json")).await {
        Ok(raw) => Some(raw),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(format!("Failed reading attachment archive: {error}")),
    };
    if let Some(raw) = catalog_raw {
        let attachments: Vec<IndexedDocument> = serde_json::from_str(&raw)
            .map_err(|error| format!("Corrupted attachment archive: {error}"))?;
        if !attachments.is_empty() {
            return Ok(true);
        }
    }

    let index_raw = match fs::read_to_string(dir.join("index.json")).await {
        Ok(raw) => raw,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(format!("Failed reading document metadata: {error}")),
    };
    let index: StoredIndexMeta = serde_json::from_str(&index_raw)
        .map_err(|error| format!("Corrupted document metadata JSON: {error}"))?;
    Ok(!index.documents.is_empty())
}

fn attachment_file_name(file_name: &str) -> String {
    file_name
        .replace('\\', "/")
        .rsplit('/')
        .next()
        .filter(|name| !name.is_empty() && *name != "." && *name != "..")
        .unwrap_or("attachment")
        .to_string()
}

fn attachment_path(dir: &Path, doc_id: &str, file_name: &str) -> PathBuf {
    dir.join("attachments")
        .join(format!("{doc_id}-{}", attachment_file_name(file_name)))
}

async fn save_archived_attachment(
    app: &AppHandle,
    thread_id: &str,
    document: &IndexedDocument,
    bytes: &[u8],
) -> Result<(), String> {
    let dir = thread_rag_dir(app, thread_id)?;
    let attachments_dir = dir.join("attachments");
    fs::create_dir_all(&attachments_dir)
        .await
        .map_err(|e| format!("Failed creating attachment archive: {e}"))?;
    fs::write(
        attachment_path(&dir, &document.doc_id, &document.file_name),
        bytes,
    )
    .await
    .map_err(|e| format!("Failed saving archived attachment '{}': {e}", document.file_name))?;

    let catalog_path = dir.join("attachments.json");
    let mut catalog = if fs::try_exists(&catalog_path).await.unwrap_or(false) {
        let raw = fs::read_to_string(&catalog_path)
            .await
            .map_err(|e| format!("Failed reading attachment archive: {e}"))?;
        serde_json::from_str::<Vec<IndexedDocument>>(&raw)
            .map_err(|e| format!("Corrupted attachment archive: {e}"))?
    } else {
        Vec::new()
    };

    if let Some(existing) = catalog.iter_mut().find(|item| item.doc_id == document.doc_id) {
        *existing = document.clone();
    } else {
        catalog.push(document.clone());
    }

    let payload = serde_json::to_string(&catalog)
        .map_err(|e| format!("Failed serializing attachment archive: {e}"))?;
    fs::write(&catalog_path, payload)
        .await
        .map_err(|e| format!("Failed updating attachment archive: {e}"))?;
    Ok(())
}

async fn update_archived_attachment(
    app: &AppHandle,
    thread_id: &str,
    document: &IndexedDocument,
) -> Result<(), String> {
    let catalog_path = thread_rag_dir(app, thread_id)?.join("attachments.json");
    let raw = fs::read_to_string(&catalog_path)
        .await
        .map_err(|e| format!("Failed reading attachment archive: {e}"))?;
    let mut catalog = serde_json::from_str::<Vec<IndexedDocument>>(&raw)
        .map_err(|e| format!("Corrupted attachment archive: {e}"))?;
    if let Some(existing) = catalog.iter_mut().find(|item| item.doc_id == document.doc_id) {
        *existing = document.clone();
    } else {
        catalog.push(document.clone());
    }
    let payload = serde_json::to_string(&catalog)
        .map_err(|e| format!("Failed serializing attachment archive: {e}"))?;
    fs::write(&catalog_path, payload)
        .await
        .map_err(|e| format!("Failed updating attachment archive: {e}"))?;
    Ok(())
}

pub async fn list_attachments(
    app: &AppHandle,
    cache: &RagCache,
    thread_id: &str,
) -> Result<Vec<ArchivedAttachment>, String> {
    let dir = thread_rag_dir(app, thread_id)?;
    let catalog_path = dir.join("attachments.json");
    let mut catalog = if fs::try_exists(&catalog_path).await.unwrap_or(false) {
        let raw = fs::read_to_string(&catalog_path)
            .await
            .map_err(|e| format!("Failed reading attachment archive: {e}"))?;
        serde_json::from_str::<Vec<IndexedDocument>>(&raw)
            .map_err(|e| format!("Corrupted attachment archive: {e}"))?
    } else {
        Vec::new()
    };
    let indexed = list_documents(app, cache, thread_id).await?;

    for document in &indexed {
        if !catalog.iter().any(|item| item.doc_id == document.doc_id) {
            catalog.push(document.clone());
        }
    }

    let mut attachments = Vec::with_capacity(catalog.len());
    for document in catalog {
        let path = attachment_path(&dir, &document.doc_id, &document.file_name);
        attachments.push(ArchivedAttachment {
            indexed: indexed.iter().any(|item| item.doc_id == document.doc_id),
            document,
            path: if fs::try_exists(&path).await.unwrap_or(false) {
                path.to_string_lossy().into_owned()
            } else {
                String::new()
            },
        });
    }
    attachments.sort_by(|a, b| b.document.added_at.cmp(&a.document.added_at));
    Ok(attachments)
}

pub async fn remove_document(
    app: &AppHandle,
    cache: &RagCache,
    thread_id: &str,
    doc_id_or_name: &str,
) -> Result<Vec<IndexedDocument>, String> {
    let mut idx = load_or_init_thread_index(app, cache, thread_id).await?;
    let needle = doc_id_or_name.trim();

    let Some(target_doc) = idx
        .documents
        .iter()
        .find(|d| d.doc_id == needle || d.file_name.eq_ignore_ascii_case(needle))
        .cloned()
    else {
        return Ok(idx.documents);
    };

    let dim = idx.embedding_dim;
    let mut kept_chunks = Vec::with_capacity(idx.chunks.len());
    let mut kept_vectors = Vec::with_capacity(idx.vectors.len());

    for (i, ch) in idx.chunks.into_iter().enumerate() {
        if ch.doc_id != target_doc.doc_id {
            if dim > 0 {
                let start = i * dim;
                let end = start + dim;
                if end <= idx.vectors.len() {
                    kept_vectors.extend_from_slice(&idx.vectors[start..end]);
                }
            }
            kept_chunks.push(ch);
        }
    }

    idx.documents.retain(|d| d.doc_id != target_doc.doc_id);
    idx.chunks = kept_chunks;
    idx.vectors = kept_vectors;
    if idx.chunks.is_empty() {
        idx.embedding_dim = 0;
    }

    persist_thread_index(app, cache, thread_id, &idx).await?;
    Ok(idx.documents)
}

pub async fn delete_thread_index(app: &AppHandle, cache: &RagCache, thread_id: &str) {
    cache.write().await.remove(thread_id);
    if let Ok(dir) = thread_rag_dir(app, thread_id) {
        let _ = fs::remove_dir_all(dir).await;
    }
}

// ---------------- 2. MULTI-FORMAT DOCUMENT + OCR PARSING ----------------

pub fn expand_user_path(raw_path: &str) -> PathBuf {
    let trimmed = raw_path.trim().trim_matches('"').trim_matches('\'');
    if let Some(rest) = trimmed.strip_prefix("~/").or_else(|| trimmed.strip_prefix("~\\")) {
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(trimmed)
}

pub async fn ingest_file_from_path(
    app: &AppHandle,
    state: &crate::AppState,
    thread_id: &str,
    raw_path: &str,
) -> Result<IndexedDocument, String> {
    let path = expand_user_path(raw_path);
    let meta = fs::metadata(&path)
        .await
        .map_err(|e| format!("Cannot access '{}': {e}", path.display()))?;

    if !meta.is_file() {
        return Err(format!("'{}' is not a regular file.", path.display()));
    }
    if meta.len() > MAX_DOCUMENT_BYTES {
        return Err(format!(
            "File is too large ({:.1} MB). Maximum supported size is 150 MB.",
            meta.len() as f64 / (1024.0 * 1024.0)
        ));
    }

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("document")
        .to_string();
    let bytes = fs::read(&path)
        .await
        .map_err(|e| format!("Failed reading '{}': {e}", file_name))?;

    ingest_bytes(app, state, thread_id, &file_name, bytes).await
}

pub async fn ingest_bytes(
    app: &AppHandle,
    state: &crate::AppState,
    thread_id: &str,
    file_name: &str,
    bytes: Vec<u8>,
) -> Result<IndexedDocument, String> {
    let _embed_guard = crate::EmbedActivityGuard::new(state);

    if bytes.is_empty() {
        return Err(format!("'{file_name}' is empty."));
    }
    if bytes.len() as u64 > MAX_DOCUMENT_BYTES {
        return Err(format!("'{file_name}' exceeds the 150 MB size limit."));
    }

    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let sha256 = format!("{:x}", hasher.finalize());

    let mut existing_idx = load_or_init_thread_index(app, &state.rag_cache, thread_id).await?;
    if let Some(pos) = existing_idx.documents.iter().position(|d| d.sha256 == sha256) {
        // Same bytes: no re-indexing, but cite the name the user attached it under now.
        let new_name = attachment_file_name(file_name);
        if existing_idx.documents[pos].file_name != new_name {
            let doc_id = existing_idx.documents[pos].doc_id.clone();
            existing_idx.documents[pos].file_name = new_name.clone();
            for ch in existing_idx.chunks.iter_mut().filter(|c| c.doc_id == doc_id) {
                ch.file_name = new_name.clone();
            }
            persist_thread_index(app, &state.rag_cache, thread_id, &existing_idx).await?;
        }
        let existing = existing_idx.documents[pos].clone();
        save_archived_attachment(app, thread_id, &existing, &bytes).await?;
        return Ok(existing);
    }

    if matches!(
        Path::new(file_name)
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("xlsx" | "xls" | "xlsm" | "numbers" | "pptx" | "ppt" | "key" | "pages" | "doc")
    ) {
        return Err(format!(
            "'{file_name}' can't be read yet. Export it as PDF or CSV (for spreadsheets) and attach that instead."
        ));
    }

    let doc_id = format!("doc_{}", &sha256[..12]);
    let archived_document = IndexedDocument {
        doc_id: doc_id.clone(),
        file_name: attachment_file_name(file_name),
        sha256: sha256.clone(),
        page_count: 0,
        chunk_count: 0,
        total_chars: 0,
        added_at: Local::now().format("%Y-%m-%d %H:%M").to_string(),
        outline: Vec::new(),
    };
    save_archived_attachment(app, thread_id, &archived_document, &bytes).await?;

    emit_progress(app, thread_id, file_name, "parsing", 0, 0, None);

    let app_for_parse = app.clone();
    let tid_for_parse = thread_id.to_string();
    let name_owned = file_name.to_string();
    let (pages, physical_pages) = tokio::task::spawn_blocking(move || {
        let physical = if name_owned.to_ascii_lowercase().ends_with(".pdf") {
            crate::ocr::pdf_page_count(&bytes)
        } else {
            0
        };
        extract_document_pages(&app_for_parse, &tid_for_parse, &name_owned, &bytes)
            .map(|pages| (pages, physical))
    })
    .await
    .map_err(|e| format!("Document parser worker failed: {e}"))?
    .map_err(|err| {
        emit_progress(app, thread_id, file_name, "error", 0, 0, Some(err.clone()));
        err
    })?;
    // Blank PDF pages are dropped from `pages`, so count from real page numbers instead.
    let page_count = pages
        .iter()
        .filter_map(|(p, _)| *p)
        .max()
        .unwrap_or(pages.len())
        .max(physical_pages);

    let total_chars: usize = pages.iter().map(|(_, t)| t.chars().count()).sum();
    if total_chars == 0 {
        let err = format!(
            "No readable text was found in '{file_name}', even after text recognition. It may be blank, a photo without text, or password-protected."
        );
        emit_progress(app, thread_id, file_name, "error", 0, 0, Some(err.clone()));
        return Err(err);
    }

    let outline = build_document_outline(&pages);
    let raw_chunks = build_overlapping_chunks(&doc_id, file_name, &pages);
    if raw_chunks.is_empty() {
        return Err(format!("Could not segment text from '{file_name}'."));
    }

    let total_chunks = raw_chunks.len();
    emit_progress(app, thread_id, file_name, "embedding", 0, total_chunks, None);

    let mut all_vectors: Vec<f32> = Vec::with_capacity(total_chunks * 384);
    let mut detected_dim = existing_idx.embedding_dim;

    for (batch_idx, batch) in raw_chunks.chunks(EMBED_BATCH_SIZE).enumerate() {
        if state
            .shutting_down
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            return Err("Application is shutting down.".into());
        }

        let inputs: Vec<String> = batch
            .iter()
            .map(|c| format_chunk_for_embedding(&c.file_name, c.page_number, &c.content))
            .collect();

        let batch_vecs = embed_texts_local(app, state, &inputs).await.map_err(|e| {
            let e = format!(
                "'{file_name}' couldn't be indexed because the local search model isn't running. Wait for the model to finish starting, then attach it again. ({e})"
            );
            emit_progress(
                app,
                thread_id,
                file_name,
                "error",
                batch_idx * EMBED_BATCH_SIZE,
                total_chunks,
                Some(e.clone()),
            );
            e
        })?;

        for vec in batch_vecs {
            if detected_dim == 0 {
                detected_dim = vec.len();
            } else if vec.len() != detected_dim {
                return Err(format!(
                    "Embedding dimension mismatch: expected {detected_dim}, got {}",
                    vec.len()
                ));
            }
            all_vectors.extend_from_slice(&vec);
        }

        let done_count = ((batch_idx + 1) * EMBED_BATCH_SIZE).min(total_chunks);
        emit_progress(
            app,
            thread_id,
            file_name,
            "embedding",
            done_count,
            total_chunks,
            None,
        );
    }

    let doc_record = IndexedDocument {
        doc_id: doc_id.clone(),
        file_name: archived_document.file_name,
        sha256,
        page_count,
        chunk_count: total_chunks,
        total_chars,
        added_at: Local::now().format("%Y-%m-%d %H:%M").to_string(),
        outline,
    };
    update_archived_attachment(app, thread_id, &doc_record).await?;

    let mut idx = load_or_init_thread_index(app, &state.rag_cache, thread_id).await?;
    if idx
        .documents
        .iter()
        .any(|d| d.file_name.eq_ignore_ascii_case(file_name))
    {
        let _ = remove_document(app, &state.rag_cache, thread_id, file_name).await?;
        idx = load_or_init_thread_index(app, &state.rag_cache, thread_id).await?;
    }

    idx.embedding_dim = detected_dim;
    idx.documents.push(doc_record.clone());
    idx.chunks.extend(raw_chunks);
    idx.vectors.extend(all_vectors);

    persist_thread_index(app, &state.rag_cache, thread_id, &idx).await?;
    emit_progress(
        app,
        thread_id,
        file_name,
        "ready",
        total_chunks,
        total_chunks,
        None,
    );

    Ok(doc_record)
}

fn format_chunk_for_embedding(file_name: &str, page_number: Option<usize>, content: &str) -> String {
    let short_name: String = file_name.chars().take(60).collect();
    match page_number {
        Some(p) => format!("[File: {short_name} | Page {p}]\n{content}"),
        None => format!("[File: {short_name}]\n{content}"),
    }
}

fn emit_progress(
    app: &AppHandle,
    thread_id: &str,
    file_name: &str,
    stage: &str,
    completed_chunks: usize,
    total_chunks: usize,
    message: Option<String>,
) {
    let _ = app.emit(
        "rag-index-progress",
        RagProgressPayload {
            thread_id: thread_id.to_string(),
            file_name: file_name.to_string(),
            stage: stage.to_string(),
            completed_chunks,
            total_chunks,
            message,
        },
    );
}

fn extract_document_pages(
    app: &AppHandle,
    thread_id: &str,
    file_name: &str,
    bytes: &[u8],
) -> Result<Vec<(Option<usize>, String)>, String> {
    let ext = Path::new(file_name)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "pdf" => extract_pdf_pages_with_ocr(app, thread_id, file_name, bytes),
        "png" | "jpg" | "jpeg" | "webp" | "heic" | "heif" | "tiff" | "tif" | "bmp" => {
            emit_progress(app, thread_id, file_name, "ocr", 0, 1, None);
            let text = crate::ocr::ocr_image_bytes_to_markdown(bytes).map_err(|_| {
                format!(
                    "Text recognition isn't available for '{file_name}' on this computer, so the image couldn't be read."
                )
            })?;
            let cleaned = normalize_document_text(&text);
            emit_progress(app, thread_id, file_name, "ocr", 1, 1, None);
            if cleaned.is_empty() {
                Ok(vec![(
                    Some(1),
                    format!(
                        "[Visual image attached: {file_name} — no printed text detected by OCR]"
                    ),
                )])
            } else {
                Ok(vec![(Some(1), cleaned)])
            }
        }
        "docx" => {
            let text = extract_docx_text_and_images(bytes)?;
            Ok(paginate_long_plain_text(&normalize_document_text(&text)))
        }
        "html" | "htm" => {
            let rendered = html2text::from_read(bytes, 110)
                .unwrap_or_else(|_| String::from_utf8_lossy(bytes).into_owned());
            Ok(paginate_long_plain_text(&normalize_document_text(&rendered)))
        }
        "txt" | "md" | "markdown" | "csv" | "tsv" | "json" | "yaml" | "yml" | "toml" | "xml"
        | "log" | "ini" | "env" | "rs" | "py" | "js" | "ts" | "tsx" | "jsx" | "c" | "cpp"
        | "h" | "hpp" | "java" | "go" | "rb" | "php" | "sql" | "sh" | "css" => {
            let text = String::from_utf8_lossy(bytes).into_owned();
            Ok(paginate_long_plain_text(&normalize_document_text(&text)))
        }
        _ => match std::str::from_utf8(bytes) {
            Ok(valid_utf8) => Ok(paginate_long_plain_text(&normalize_document_text(
                valid_utf8,
            ))),
            Err(_) => Err(format!(
                "Unsupported binary file '.{ext}'. Supported: PDF, DOCX, PNG/JPG/WEBP/HEIC/TIFF/BMP, HTML, MD, CSV, JSON, TXT, and code."
            )),
        },
    }
}

fn paginate_long_plain_text(cleaned: &str) -> Vec<(Option<usize>, String)> {
    if cleaned.is_empty() {
        return Vec::new();
    }
    if cleaned.chars().count() <= 3_200 {
        return vec![(Some(1), cleaned.to_string())];
    }

    let mut sections = Vec::new();
    let mut current = String::new();
    let mut current_chars = 0usize;
    let mut page_no = 1usize;

    for line in cleaned.lines() {
        let line_chars = line.chars().count() + 1;
        if current_chars >= 2_800 && (line.is_empty() || current_chars + line_chars > 3_600) {
            let trimmed = current.trim().to_string();
            if !trimmed.is_empty() {
                sections.push((Some(page_no), trimmed));
                page_no += 1;
            }
            current.clear();
            current_chars = 0;
        }
        if !current.is_empty() {
            current.push('\n');
        }
        current.push_str(line);
        current_chars += line_chars;
    }

    let tail = current.trim().to_string();
    if !tail.is_empty() {
        sections.push((Some(page_no), tail));
    }
    sections
}

/// Keeps selectable text and supplements it with OCR for image-heavy or image-only pages.
fn extract_pdf_pages_with_ocr(
    app: &AppHandle,
    thread_id: &str,
    file_name: &str,
    bytes: &[u8],
) -> Result<Vec<(Option<usize>, String)>, String> {
    let native_page_count = crate::ocr::pdf_page_count(bytes);
    let image_pages = pdf_pages_with_substantial_images(bytes);

    let extracted_pages: Vec<String> = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pdf_extract::extract_text_from_mem_by_pages(bytes)
    }))
    .ok()
    .and_then(|r| r.ok())
    .unwrap_or_default();

    let total_pages = native_page_count.max(extracted_pages.len());
    if total_pages == 0 {
        let whole = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pdf_extract::extract_text_from_mem(bytes)
        }))
        .ok()
        .and_then(|r| r.ok())
        .unwrap_or_default();
        return Ok(paginate_long_plain_text(&normalize_document_text(&whole)));
    }

    let mut out = Vec::with_capacity(total_pages);

    for page_idx in 0..total_pages {
        let raw_text = extracted_pages
            .get(page_idx)
            .map(String::as_str)
            .unwrap_or("");
        let cleaned_text = normalize_document_text(raw_text);
        let non_ws_len = cleaned_text.chars().filter(|c| !c.is_whitespace()).count();

        emit_progress(
            app,
            thread_id,
            file_name,
            "parsing",
            page_idx + 1,
            total_pages,
            None,
        );

        let page_number = page_idx + 1;
        let has_substantial_image = image_pages
            .as_ref()
            .map_or(true, |pages| pages.contains(&page_number));
        let should_ocr =
            native_page_count > page_idx && (has_substantial_image || non_ws_len < 55);

        let final_page_text = if should_ocr {
            emit_progress(
                app,
                thread_id,
                file_name,
                "ocr",
                page_idx + 1,
                total_pages,
                None,
            );
            match crate::ocr::ocr_pdf_page_to_markdown(bytes, page_idx) {
                Ok(ocr_md) => {
                    let ocr_clean = normalize_document_text(&ocr_md);
                    merge_ocr_text(&cleaned_text, &ocr_clean)
                }
                Err(_) => cleaned_text,
            }
        } else {
            cleaned_text
        };

        if !final_page_text.is_empty() {
            out.push((Some(page_idx + 1), final_page_text));
        }
    }

    Ok(out)
}

fn pdf_pages_with_substantial_images(bytes: &[u8]) -> Option<HashSet<usize>> {
    let document = lopdf::Document::load_mem(bytes).ok()?;
    let mut image_pages = HashSet::new();

    for (page_number, page_id) in document.get_pages() {
        match document.get_page_images(page_id) {
            Ok(images) => {
                if images.iter().any(|image| {
                    image.width >= 128
                        && image.height >= 80
                        && image.width.saturating_mul(image.height) >= 30_000
                }) {
                    image_pages.insert(page_number as usize);
                }
            }
            Err(_) => {
                // If a page's image resources are unusual, OCR it rather than risk missing content.
                image_pages.insert(page_number as usize);
            }
        }
    }

    Some(image_pages)
}

fn merge_ocr_text(selectable_text: &str, ocr_text: &str) -> String {
    let selectable_text = selectable_text.trim();
    let mut comparison_text = selectable_text.to_string();
    let mut additional_lines = Vec::new();

    for line in ocr_text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        if is_ocr_line_duplicate(line, &comparison_text) {
            continue;
        }
        additional_lines.push(line.to_string());
        comparison_text.push('\n');
        comparison_text.push_str(line);
    }

    if additional_lines.is_empty() {
        return selectable_text.to_string();
    }
    let additional_text = additional_lines.join("\n");
    if selectable_text.is_empty() {
        additional_text
    } else {
        format!("{selectable_text}\n\nText found in images:\n{additional_text}")
    }
}

fn is_ocr_line_duplicate(line: &str, existing_text: &str) -> bool {
    let normalize = |text: &str| {
        text.chars()
            .filter(|ch| ch.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };

    let normalized_line = normalize(line);
    let normalized_existing = normalize(existing_text);
    if normalized_line.len() >= 8 && normalized_existing.contains(&normalized_line) {
        return true;
    }

    let words: Vec<String> = line
        .split_whitespace()
        .map(normalize)
        .filter(|word| word.chars().count() > 2)
        .collect();
    if words.len() < 3 {
        return false;
    }

    let existing_words: HashSet<String> = existing_text
        .split_whitespace()
        .map(normalize)
        .filter(|word| word.chars().count() > 2)
        .collect();
    let matching_words = words
        .iter()
        .filter(|word| existing_words.contains(*word))
        .count();
    matching_words * 5 >= words.len() * 4
}

#[cfg(test)]
mod rag_safety_tests {
    use super::{location_unit, validate_rag_thread_id};

    #[test]
    fn thread_ids_are_rejected_not_rewritten() {
        assert!(validate_rag_thread_id("a_b").is_ok());
        assert!(validate_rag_thread_id("a/b").is_err());
        assert!(validate_rag_thread_id("../x").is_err());
        assert!(validate_rag_thread_id("").is_err());
    }

    #[test]
    fn only_pdfs_have_pages() {
        assert_eq!(location_unit("Report.PDF"), "page");
        assert_eq!(location_unit("notes.docx"), "section");
        assert_eq!(location_unit("data.csv"), "section");
    }
}

#[cfg(test)]
mod pdf_ocr_tests {
    use super::merge_ocr_text;

    #[test]
    fn merges_new_image_text_without_repeating_selectable_lines() {
        let merged = merge_ocr_text(
            "Revenue grew by 12% this year.",
            "Revenue grew by 12% this year\nNorth region led growth",
        );

        assert_eq!(
            merged,
            "Revenue grew by 12% this year.\n\nText found in images:\nNorth region led growth"
        );
    }

    #[test]
    fn uses_ocr_text_for_image_only_pages() {
        assert_eq!(
            merge_ocr_text("", "Chart title\nNorth region"),
            "Chart title\nNorth region"
        );
    }
}

fn extract_docx_text(bytes: &[u8]) -> Result<String, String> {
    let cursor = Cursor::new(bytes);
    let mut archive =
        zip::ZipArchive::new(cursor).map_err(|e| format!("Invalid DOCX archive: {e}"))?;

    let mut xml = String::new();
    {
        let mut doc_xml = archive
            .by_name("word/document.xml")
            .map_err(|_| "DOCX is missing word/document.xml".to_string())?;
        (&mut doc_xml)
            .take(MAX_DOCX_XML_BYTES + 1)
            .read_to_string(&mut xml)
            .map_err(|e| format!("Failed reading DOCX XML stream: {e}"))?;
    }
    if xml.len() as u64 > MAX_DOCX_XML_BYTES {
        return Err("This Word document's text is too large to read (over 64 MB uncompressed).".into());
    }

    let mut reader = Reader::from_str(&xml);
    let mut out = String::with_capacity(xml.len() / 3);
    let mut in_table_row = false;

    loop {
        match reader.read_event() {
            Ok(Event::Start(ref e)) => match e.local_name().into_inner() {
                "tr" => in_table_row = true,
                "tab" => out.push('\t'),
                "br" | "cr" => out.push('\n'),
                _ => {}
            },
            Ok(Event::Empty(ref e)) => match e.local_name().into_inner() {
                "tab" => out.push('\t'),
                "br" | "cr" | "p" => out.push('\n'),
                _ => {}
            },
            Ok(Event::Text(e)) => out.push_str(&e),
            Ok(Event::CData(e)) => out.push_str(&e),
            Ok(Event::GeneralRef(e)) => {
                let entity: &str = &e;
                if let Some(hex) = entity
                    .strip_prefix("#x")
                    .or_else(|| entity.strip_prefix("#X"))
                {
                    if let Some(ch) = u32::from_str_radix(hex, 16).ok().and_then(char::from_u32) {
                        out.push(ch);
                    }
                } else if let Some(dec) = entity.strip_prefix('#') {
                    if let Some(ch) = dec.parse::<u32>().ok().and_then(char::from_u32) {
                        out.push(ch);
                    }
                } else {
                    match entity {
                        "amp" => out.push('&'),
                        "lt" => out.push('<'),
                        "gt" => out.push('>'),
                        "quot" => out.push('"'),
                        "apos" => out.push('\''),
                        _ => {}
                    }
                }
            }
            Ok(Event::End(ref e)) => match e.local_name().into_inner() {
                "tc" => out.push_str(" | "),
                "tr" => {
                    in_table_row = false;
                    out.push('\n');
                }
                "p" => {
                    if in_table_row {
                        out.push(' ');
                    } else {
                        out.push('\n');
                    }
                }
                _ => {}
            },
            Ok(Event::Eof) => break,
            Err(e) => return Err(format!("Failed parsing DOCX XML: {e}")),
            _ => {}
        }
    }

    Ok(out)
}

fn extract_docx_text_and_images(bytes: &[u8]) -> Result<String, String> {
    let mut combined = extract_docx_text(bytes)?;

    let cursor = Cursor::new(bytes);
    if let Ok(mut archive) = zip::ZipArchive::new(cursor) {
        let media_names: Vec<String> = (0..archive.len())
            .filter_map(|i| {
                let entry = archive.by_index(i).ok()?;
                let name = entry.name().ok()?.into_owned();
                let low = name.to_ascii_lowercase();
                if low.starts_with("word/media/")
                    && (low.ends_with(".png")
                        || low.ends_with(".jpg")
                        || low.ends_with(".jpeg")
                        || low.ends_with(".webp")
                        || low.ends_with(".bmp")
                        || low.ends_with(".tif")
                        || low.ends_with(".tiff"))
                    && entry.size() >= 8_192
                    && entry.size() <= MAX_DOCX_IMAGE_BYTES
                {
                    Some(name)
                } else {
                    None
                }
            })
            .take(16)
            .collect();

        for media_path in media_names {
            if let Ok(mut entry) = archive.by_name(&media_path) {
                let mut img_bytes = Vec::new();
                if (&mut entry)
                    .take(MAX_DOCX_IMAGE_BYTES)
                    .read_to_end(&mut img_bytes)
                    .is_ok()
                {
                    if let Ok(ocr_md) = crate::ocr::ocr_image_bytes_to_markdown(&img_bytes) {
                        let clean = ocr_md.trim();
                        if clean.len() >= 15 {
                            let short = Path::new(&media_path)
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or(&media_path);
                            combined.push_str(&format!("\n\n[Embedded Image: {short}]\n{clean}"));
                        }
                    }
                }
            }
        }
    }

    Ok(combined)
}

fn normalize_document_text(raw: &str) -> String {
    let mut lines = Vec::new();
    let mut prev_blank = false;

    for raw_line in raw.replace("\r\n", "\n").replace('\r', "\n").lines() {
        let filtered: String = raw_line
            .chars()
            .filter(|&c| c == '\t' || (!c.is_control() && c != '\u{FFFD}'))
            .collect();

        let cleaned_line = clean_line_leaders_and_columns(filtered.trim());
        if cleaned_line.is_empty() {
            if !prev_blank && !lines.is_empty() {
                lines.push(String::new());
                prev_blank = true;
            }
        } else {
            lines.push(cleaned_line);
            prev_blank = false;
        }
    }

    lines.join("\n").trim().to_string()
}

fn clean_line_leaders_and_columns(line: &str) -> String {
    if line.is_empty() {
        return String::new();
    }

    let mut col_norm = String::with_capacity(line.len());
    let mut space_run = 0usize;
    for ch in line.chars() {
        if ch == '\t' {
            space_run = 0;
            col_norm.push_str(" | ");
        } else if ch == ' ' {
            space_run += 1;
        } else {
            if space_run >= 3 {
                col_norm.push_str(" | ");
            } else if space_run > 0 {
                col_norm.push(' ');
            }
            space_run = 0;
            col_norm.push(ch);
        }
    }

    let mut collapsed = col_norm;
    while collapsed.contains(". . . .") {
        collapsed = collapsed.replace(". . . .", "...");
    }

    let mut out = String::with_capacity(collapsed.len());
    let mut last_punct: Option<char> = None;
    let mut punct_run = 0usize;

    for ch in collapsed.chars() {
        if matches!(ch, '.' | '_' | '-' | '=' | '*' | '·' | '…') {
            if last_punct == Some(ch) {
                punct_run += 1;
            } else {
                last_punct = Some(ch);
                punct_run = 1;
            }
            if punct_run <= 3 {
                out.push(ch);
            }
        } else {
            last_punct = None;
            punct_run = 0;
            out.push(ch);
        }
    }

    out.trim().to_string()
}

fn build_document_outline(pages: &[(Option<usize>, String)]) -> Vec<String> {
    if pages.is_empty() {
        return Vec::new();
    }

    let step = (pages.len() / 24).max(1);
    let mut outline = Vec::new();

    for (idx, (page_no, text)) in pages.iter().enumerate() {
        let heading = text.lines().map(str::trim).find(|l| {
            let len = l.chars().count();
            (4..=90).contains(&len)
                && l.chars().any(|c| c.is_alphabetic())
                && !l
                    .chars()
                    .all(|c| c.is_ascii_digit() || c.is_ascii_punctuation())
        });

        let is_likely_section_header = heading
            .map(|h| h.starts_with('#') || (!h.ends_with('.') && h.chars().count() <= 68))
            .unwrap_or(false);

        if (idx % step == 0 || is_likely_section_header) && outline.len() < 28 {
            if let Some(h) = heading {
                let preview: String = h.chars().take(72).collect();
                let entry = match page_no {
                    Some(p) => format!("p.{p}: {preview}"),
                    None => preview,
                };
                if !outline.contains(&entry) {
                    outline.push(entry);
                }
            }
        }
    }

    outline
}

// ---------------- 3. TOKEN-SAFE STRUCTURE-AWARE CHUNKER ----------------

fn estimate_bert_tokens(s: &str) -> usize {
    let mut tokens = 6usize;
    let mut alpha_run = 0usize;
    let mut digit_run = 0usize;

    let flush = |a: &mut usize, d: &mut usize, tok: &mut usize| {
        if *a > 0 {
            *tok += (*a + 2) / 3;
            *a = 0;
        }
        if *d > 0 {
            *tok += (*d + 1) / 2;
            *d = 0;
        }
    };

    for ch in s.chars() {
        if ch.is_ascii_alphabetic() {
            if digit_run > 0 {
                tokens += (digit_run + 1) / 2;
                digit_run = 0;
            }
            alpha_run += 1;
        } else if ch.is_ascii_digit() {
            if alpha_run > 0 {
                tokens += (alpha_run + 2) / 3;
                alpha_run = 0;
            }
            digit_run += 1;
        } else if ch.is_whitespace() {
            flush(&mut alpha_run, &mut digit_run, &mut tokens);
        } else if ch.is_ascii_punctuation() {
            flush(&mut alpha_run, &mut digit_run, &mut tokens);
            tokens += 1;
        } else {
            flush(&mut alpha_run, &mut digit_run, &mut tokens);
            tokens += 2;
        }
    }
    flush(&mut alpha_run, &mut digit_run, &mut tokens);
    tokens
}

fn build_overlapping_chunks(
    doc_id: &str,
    file_name: &str,
    pages: &[(Option<usize>, String)],
) -> Vec<DocumentChunk> {
    let mut chunks = Vec::new();
    let mut chunk_index = 0usize;

    let header_overhead =
        estimate_bert_tokens(&format_chunk_for_embedding(file_name, Some(999), ""));
    let token_budget = CHUNK_MAX_EST_TOKENS
        .saturating_sub(header_overhead)
        .max(180);

    for (page_num, text) in pages {
        let chars: Vec<char> = text.chars().collect();
        if chars.is_empty() {
            continue;
        }

        let mut start = 0usize;
        while start < chars.len() {
            let char_cap_end = (start + CHUNK_MAX_CHARS).min(chars.len());
            let token_safe_max = find_token_safe_limit(&chars, start, char_cap_end, token_budget);

            let end = if token_safe_max == chars.len() {
                token_safe_max
            } else {
                find_natural_break(&chars, start, token_safe_max)
            };

            let slice: String = chars[start..end].iter().collect();
            let cleaned = slice.trim().to_string();
            if !cleaned.is_empty() {
                chunks.push(DocumentChunk {
                    doc_id: doc_id.to_string(),
                    file_name: file_name.to_string(),
                    chunk_index,
                    page_number: *page_num,
                    content: cleaned,
                });
                chunk_index += 1;
            }

            if end >= chars.len() {
                break;
            }

            let span = end.saturating_sub(start);
            let overlap = CHUNK_OVERLAP_CHARS.min(span / 3);
            let next_start = end.saturating_sub(overlap);
            start = if next_start <= start {
                end
            } else {
                align_forward_word_boundary(&chars, next_start, end)
            };
        }
    }

    chunks
}

fn find_token_safe_limit(
    chars: &[char],
    start: usize,
    initial_end: usize,
    max_tokens: usize,
) -> usize {
    let candidate: String = chars[start..initial_end].iter().collect();
    if estimate_bert_tokens(&candidate) <= max_tokens {
        return initial_end;
    }

    let mut lo = (start + 80).min(initial_end);
    let mut hi = initial_end;
    let mut best = lo;

    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let sub: String = chars[start..mid].iter().collect();
        if estimate_bert_tokens(&sub) <= max_tokens {
            best = mid;
            lo = mid + 1;
        } else {
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        }
    }
    best.max((start + 64).min(initial_end))
}

fn find_natural_break(chars: &[char], start: usize, max_end: usize) -> usize {
    let span = max_end.saturating_sub(start);
    if span < 120 {
        return max_end;
    }
    let min_break = start + (span / 2);

    for i in (min_break..max_end).rev() {
        if chars[i] == '\n' && i > start && chars[i - 1] == '\n' {
            return i + 1;
        }
    }
    for i in (min_break..max_end).rev() {
        if chars[i] == '\n' {
            return i + 1;
        }
    }
    for i in (min_break..max_end).rev() {
        if chars[i].is_whitespace() && i > start && matches!(chars[i - 1], '.' | '?' | '!') {
            return i + 1;
        }
    }
    for i in (min_break..max_end).rev() {
        if chars[i].is_whitespace() {
            return i + 1;
        }
    }

    max_end
}

fn align_forward_word_boundary(chars: &[char], pos: usize, limit: usize) -> usize {
    let mut idx = pos;
    while idx < limit && !chars[idx].is_whitespace() {
        idx += 1;
    }
    while idx < limit && chars[idx].is_whitespace() {
        idx += 1;
    }
    if idx >= limit {
        pos
    } else {
        idx
    }
}

// ---------------- 4. SERIALIZED, SELF-HEALING LOCAL EMBEDDING CLIENT ----------------

async fn embed_texts_local(
    app: &AppHandle,
    state: &crate::AppState,
    texts: &[String],
) -> Result<Vec<Vec<f32>>, String> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }

    let _activity = crate::EmbedActivityGuard::new(state);
    let _serial_lock = state.embed_request_lock.lock().await;

    let mut port = crate::ensure_embedding_sidecar(app, state).await?;

    match try_embed_http(&state.http, port, texts).await {
        Ok(vecs) => {
            touch_embed_heartbeat(state);
            return Ok(vecs);
        }
        Err(EmbedHttpError::Transport(_)) => {
            port = crate::restart_embedding_sidecar(app, state).await?;
            if let Ok(vecs) = try_embed_http(&state.http, port, texts).await {
                touch_embed_heartbeat(state);
                return Ok(vecs);
            }
        }
        Err(EmbedHttpError::ServerStatus(_, _)) => {}
    }

    let mut out = Vec::with_capacity(texts.len());
    for text in texts {
        let mut embedded: Option<Vec<f32>> = None;
        for cap in [usize::MAX, 700, 460, 280] {
            let candidate: String = if cap == usize::MAX {
                text.clone()
            } else {
                text.chars().take(cap).collect()
            };
            match try_embed_http(&state.http, port, &[candidate]).await {
                Ok(mut v) if !v.is_empty() => {
                    embedded = Some(v.swap_remove(0));
                    break;
                }
                Err(EmbedHttpError::Transport(_)) => {
                    port = crate::restart_embedding_sidecar(app, state).await?;
                }
                _ => continue,
            }
        }

        match embedded {
            Some(v) => {
                touch_embed_heartbeat(state);
                out.push(v);
            }
            None => {
                return Err(
                    "Local embedding engine could not process a document chunk after retries."
                        .into(),
                );
            }
        }
    }

    Ok(out)
}

fn touch_embed_heartbeat(state: &crate::AppState) {
    if let Ok(mut slot) = state.embed_process.lock() {
        slot.last_active = Instant::now();
    }
}

async fn try_embed_http(
    http: &reqwest::Client,
    embed_port: u16,
    texts: &[String],
) -> Result<Vec<Vec<f32>>, EmbedHttpError> {
    let url = format!("http://127.0.0.1:{embed_port}/v1/embeddings");
    let body = json!({
        "input": texts,
        "encoding_format": "float"
    });

    let resp = http
        .post(&url)
        .json(&body)
        .timeout(Duration::from_secs(90))
        .send()
        .await
        .map_err(|e| EmbedHttpError::Transport(format!("Embedding request failed: {e}")))?;

    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let err_body = resp.text().await.unwrap_or_default();
        return Err(EmbedHttpError::ServerStatus(code, err_body));
    }

    let parsed: Value = resp
        .json()
        .await
        .map_err(|e| EmbedHttpError::Transport(format!("Invalid embedding JSON: {e}")))?;

    let arr = parsed["data"].as_array().ok_or_else(|| {
        EmbedHttpError::ServerStatus(500, "Missing `data` array in embedding response.".into())
    })?;

    let mut ordered: Vec<(usize, Vec<f32>)> = Vec::with_capacity(arr.len());
    for (fallback_idx, item) in arr.iter().enumerate() {
        let idx = item["index"].as_u64().unwrap_or(fallback_idx as u64) as usize;
        let raw_floats = item["embedding"].as_array().ok_or_else(|| {
            EmbedHttpError::ServerStatus(500, "Missing `embedding` float array.".into())
        })?;

        let mut vec: Vec<f32> = Vec::with_capacity(raw_floats.len());
        for v in raw_floats {
            vec.push(v.as_f64().unwrap_or(0.0) as f32);
        }
        l2_normalize(&mut vec);
        ordered.push((idx, vec));
    }

    ordered.sort_by_key(|(idx, _)| *idx);
    Ok(ordered.into_iter().map(|(_, v)| v).collect())
}

fn l2_normalize(vec: &mut [f32]) {
    let norm_sq: f32 = vec.iter().map(|&x| x * x).sum();
    let norm = norm_sq.sqrt();
    if norm > 1e-12 {
        for x in vec.iter_mut() {
            *x /= norm;
        }
    }
}

fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

// ---------------- 5. PAGE-DIVERSIFIED HYBRID RAG & VISUAL PAGE INSPECTION ----------------

pub async fn search_thread_documents(
    app: &AppHandle,
    state: &crate::AppState,
    thread_id: &str,
    query: &str,
    file_filter: Option<&str>,
    top_k: usize,
) -> Result<Vec<RetrievedPassage>, String> {
    let idx = load_or_init_thread_index(app, &state.rag_cache, thread_id).await?;
    if idx.chunks.is_empty() {
        return Ok(Vec::new());
    }

    let trimmed_q = query.trim();
    if trimmed_q.is_empty() {
        return Ok(Vec::new());
    }

    let bounded_q: String = trimmed_q.chars().take(600).collect();
    let prefixed_query = format!("{BGE_QUERY_PREFIX}{bounded_q}");
    // If the embedding model is down, fall back to keyword matching instead of returning nothing.
    let q_vec: Option<Vec<f32>> = match embed_texts_local(app, state, &[prefixed_query]).await {
        Ok(mut v) if !v.is_empty() && idx.embedding_dim > 0 && v[0].len() == idx.embedding_dim => {
            Some(v.swap_remove(0))
        }
        _ => None,
    };
    let keyword_only = q_vec.is_none();

    let query_terms = tokenize_terms(&bounded_q);
    let total_n = idx.chunks.len().max(1) as f32;

    let lower_chunks: Vec<String> = idx.chunks.iter().map(|c| c.content.to_lowercase()).collect();
    let term_idfs: Vec<(String, f32)> = query_terms
        .into_iter()
        .map(|term| {
            let df = lower_chunks
                .iter()
                .filter(|c| c.contains(term.as_str()))
                .count() as f32;
            let idf = (1.0 + total_n / (1.0 + df)).ln();
            (term, idf)
        })
        .collect();
    let total_idf: f32 = term_idfs.iter().map(|(_, w)| *w).sum::<f32>().max(1e-6);

    let lower_phrase = bounded_q.to_lowercase();
    let dim = idx.embedding_dim;
    let mut scored: Vec<(f32, usize)> = Vec::with_capacity(idx.chunks.len());

    for (i, chunk) in idx.chunks.iter().enumerate() {
        if let Some(filter) = file_filter.map(str::trim).filter(|s| !s.is_empty()) {
            let filter_low = filter.to_lowercase();
            if !chunk.file_name.to_lowercase().contains(&filter_low) && chunk.doc_id != filter {
                continue;
            }
        }

        let lexical_sim =
            compute_idf_lexical_score(&lower_chunks[i], &term_idfs, total_idf, &lower_phrase);
        let hybrid_score = match &q_vec {
            Some(q) => {
                let start = i * dim;
                let end = start + dim;
                if end > idx.vectors.len() {
                    break;
                }
                0.76 * dot_product(q, &idx.vectors[start..end]) + 0.24 * lexical_sim
            }
            None => {
                if lexical_sim <= 0.0 {
                    continue;
                }
                lexical_sim
            }
        };

        scored.push((hybrid_score, i));
    }

    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let k = top_k.clamp(1, 12);
    let mut selected_indices: Vec<(f32, usize)> = Vec::with_capacity(k);
    let mut per_page_counts: HashMap<(String, Option<usize>), usize> = HashMap::new();

    for &(score, pos) in &scored {
        if selected_indices.len() >= k {
            break;
        }
        let ch = &idx.chunks[pos];
        let key = (ch.doc_id.clone(), ch.page_number);
        let count = per_page_counts.entry(key).or_insert(0);
        if *count < 2 {
            *count += 1;
            selected_indices.push((score, pos));
        }
    }

    if selected_indices.len() < k {
        for &(score, pos) in &scored {
            if selected_indices.len() >= k {
                break;
            }
            if !selected_indices.iter().any(|&(_, p)| p == pos) {
                selected_indices.push((score, pos));
            }
        }
    }

    let mut results: Vec<RetrievedPassage> = Vec::with_capacity(selected_indices.len());
    for (score, chunk_pos) in selected_indices {
        let ch = &idx.chunks[chunk_pos];
        if let Some(existing) = results.iter_mut().find(|r| {
            r.file_name == ch.file_name
                && r.page_number == ch.page_number
                && (r.chunk_index + 1 == ch.chunk_index || ch.chunk_index + 1 == r.chunk_index)
        }) {
            if ch.chunk_index > existing.chunk_index {
                existing.content = merge_overlapping_texts(&existing.content, &ch.content);
            } else {
                existing.content = merge_overlapping_texts(&ch.content, &existing.content);
                existing.chunk_index = ch.chunk_index;
            }
            existing.score = existing.score.max(score);
            continue;
        }

        results.push(RetrievedPassage {
            file_name: ch.file_name.clone(),
            page_number: ch.page_number,
            chunk_index: ch.chunk_index,
            score,
            content: ch.content.clone(),
            keyword_only,
        });
    }

    Ok(results)
}

fn merge_overlapping_texts(first: &str, second: &str) -> String {
    let f_chars: Vec<char> = first.chars().collect();
    let s_chars: Vec<char> = second.chars().collect();
    let max_check = f_chars
        .len()
        .min(s_chars.len())
        .min(CHUNK_OVERLAP_CHARS + 60);

    for overlap in (24..=max_check).rev() {
        if f_chars[f_chars.len() - overlap..] == s_chars[..overlap] {
            let mut combined: String = f_chars.into_iter().collect();
            let rest: String = s_chars[overlap..].iter().collect();
            combined.push_str(&rest);
            return combined;
        }
    }
    format!("{first}\n{second}")
}

pub async fn read_document_pages(
    app: &AppHandle,
    cache: &RagCache,
    thread_id: &str,
    file_name: &str,
    start_page: usize,
    end_page: usize,
) -> Result<Value, String> {
    let idx = load_or_init_thread_index(app, cache, thread_id).await?;
    let needle = file_name.trim().to_lowercase();

    let Some(doc) = idx
        .documents
        .iter()
        .find(|d| {
            needle.is_empty()
                || d.file_name.to_lowercase().contains(&needle)
                || d.doc_id.eq_ignore_ascii_case(&needle)
        })
        .cloned()
    else {
        return Ok(json!({
            "error": format!("No indexed document matching '{file_name}' in this chat.")
        }));
    };

    let p_start = start_page.max(1);
    let p_end = end_page.max(p_start).min(p_start + 3);

    let mut pages_out = Vec::new();
    for page_no in p_start..=p_end {
        let page_chunks: Vec<&DocumentChunk> = idx
            .chunks
            .iter()
            .filter(|c| c.doc_id == doc.doc_id && c.page_number == Some(page_no))
            .collect();

        if page_chunks.is_empty() {
            continue;
        }

        let mut merged = page_chunks[0].content.clone();
        for next in page_chunks.iter().skip(1) {
            merged = merge_overlapping_texts(&merged, &next.content);
        }

        pages_out.push(json!({
            "page_number": page_no,
            "unit": location_unit(&doc.file_name),
            "content": merged
        }));
    }

    Ok(json!({
        "file_name": doc.file_name,
        "total_pages": doc.page_count,
        "requested_range": [p_start, p_end],
        "pages": pages_out
    }))
}

pub async fn read_sequential_chunks(
    app: &AppHandle,
    cache: &RagCache,
    thread_id: &str,
    file_name: &str,
    start_chunk: usize,
    count: usize,
) -> Result<Value, String> {
    let idx = load_or_init_thread_index(app, cache, thread_id).await?;
    let needle = file_name.trim().to_lowercase();

    let matching: Vec<&DocumentChunk> = idx
        .chunks
        .iter()
        .filter(|c| {
            needle.is_empty()
                || c.file_name.to_lowercase().contains(&needle)
                || c.doc_id.eq_ignore_ascii_case(&needle)
        })
        .collect();

    if matching.is_empty() {
        return Ok(json!({
            "error": format!("No indexed document matching '{file_name}' in this chat.")
        }));
    }

    let capped_count = count.clamp(1, 6);
    let total_in_doc = matching.len();
    let selected: Vec<Value> = matching
        .into_iter()
        .filter(|c| c.chunk_index >= start_chunk)
        .take(capped_count)
        .map(|c| {
            json!({
                "file_name": c.file_name,
                "chunk_index": c.chunk_index,
                "page_number": c.page_number,
                "content": c.content
            })
        })
        .collect();

    Ok(json!({
        "total_chunks_in_document": total_in_doc,
        "returned_chunks": selected
    }))
}

pub async fn inspect_pdf_page_visually(
    app: &AppHandle,
    cache: &RagCache,
    thread_id: &str,
    file_name: &str,
    page_number_one_based: usize,
) -> Result<(String, Vec<u8>), String> {
    let idx = load_or_init_thread_index(app, cache, thread_id).await?;
    let needle = file_name.trim().to_lowercase();

    let doc = idx
        .documents
        .iter()
        .find(|d| {
            needle.is_empty()
                || d.file_name.to_lowercase().contains(&needle)
                || d.doc_id.eq_ignore_ascii_case(&needle)
        })
        .cloned()
        .ok_or_else(|| format!("No indexed PDF matching '{file_name}' found in this chat."))?;

    let rag_dir = thread_rag_dir(app, thread_id)?;
    let blob_path = attachment_path(&rag_dir, &doc.doc_id, &doc.file_name);

    let pdf_bytes = match fs::read(&blob_path).await {
        Ok(bytes) => bytes,
        Err(_) => {
            let legacy_path = rag_dir
                .join("blobs")
                .join(format!("{}.pdf", doc.doc_id));
            fs::read(&legacy_path).await.map_err(|_| {
                format!(
                    "Original PDF bytes for '{}' are unavailable for visual rendering.",
                    doc.file_name
                )
            })?
        }
    };

    let zero_idx = page_number_one_based.saturating_sub(1);
    tokio::task::spawn_blocking(move || {
        let jpeg = crate::ocr::render_pdf_page_jpeg(&pdf_bytes, zero_idx, 1280)?;
        let ocr_md = crate::ocr::ocr_pdf_page_to_markdown(&pdf_bytes, zero_idx).unwrap_or_default();
        Ok((ocr_md, jpeg))
    })
    .await
    .map_err(|e| format!("Visual PDF renderer task failed: {e}"))?
}

fn tokenize_terms(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    text.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_' && c != '.')
        .map(|t| t.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase())
        .filter(|t| t.len() >= 2 && seen.insert(t.clone()))
        .collect()
}

fn compute_idf_lexical_score(
    lower_content: &str,
    term_idfs: &[(String, f32)],
    total_idf: f32,
    lower_phrase: &str,
) -> f32 {
    if term_idfs.is_empty() {
        return 0.0;
    }
    let matched_idf: f32 = term_idfs
        .iter()
        .filter(|(term, _)| lower_content.contains(term.as_str()))
        .map(|(_, idf)| *idf)
        .sum();

    let coverage = matched_idf / total_idf;
    let phrase_bonus = if lower_phrase.len() >= 5 && lower_content.contains(lower_phrase) {
        0.22
    } else {
        0.0
    };
    (coverage + phrase_bonus).min(1.0)
}
