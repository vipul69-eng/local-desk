use base64::Engine as _;
use chrono::{Local, Utc};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;
use tauri::webview::PageLoadEvent;
use tauri::{AppHandle, Emitter, Manager, WebviewUrl, WebviewWindow, WebviewWindowBuilder};
use tokio::fs;
use tokio::sync::oneshot;

static NEXT_TIMER_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_WEBVIEW_ID: AtomicU64 = AtomicU64::new(1);

/// Optional remote SearXNG URL (e.g. Some("https://search.yourdomain.com")).
/// When None, `web_search` runs via Tauri's hidden native OS WebView with zero Docker or keys.
const DEFAULT_REMOTE_SEARXNG_URL: Option<&str> = None;

const MAX_WEBPAGE_BYTES: usize = 1_500_000;
const DEFAULT_PAGE_CHUNK_CHARS: usize = 4_000;
const MAX_TIMER_SECONDS: u64 = 86_400;

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(rename_all = "camelCase")]
pub struct AssistantConfig {
    pub searxng_url: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct StoredRecord {
    pub id: u64,
    pub collection: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    pub completed: bool,
    pub updated_at: String,
}

#[derive(Serialize, Clone, Debug)]
pub struct TimerUpdatePayload {
    pub id: u64,
    pub label: String,
    pub remaining_secs: u64,
    pub done: bool,
}

struct HiddenWindowGuard(WebviewWindow);
impl Drop for HiddenWindowGuard {
    fn drop(&mut self) {
        let _ = self.0.destroy();
    }
}

// ---------------- 1. SYSTEM PROMPT ----------------

/// Always in the prompt, in every mode and window. The history carries earlier turns, some of
/// them unanswered or cut off; a small model otherwise tends to answer those again instead of
/// the newest message.
const CONVERSATION_RULE: &str = "Reply to the user's last message. Earlier messages are context: use them to understand what the last message refers to (for example 'yes', 'that one', 'the second one'). Do not answer an earlier question again unless the last message asks for it. An assistant message that is only '…' had no words: if an app note after it says what you did, that was done; otherwise that reply was never given. An assistant message that ends with ' …' was cut off. Do not finish or repeat either. A line that starts with '(App note' was written by the app, not by the user.";

pub fn build_system_prompt(
    allow_online: bool,
    attached_docs: &[crate::rag::IndexedDocument],
    rag_passages: &[crate::rag::RetrievedPassage],
    response_style: Option<&str>,
    language: Option<&str>,
    user_name: Option<&str>,
) -> String {
    let now = Local::now();
    let today_human = now.format("%A, %B %d, %Y").to_string();
    let today_iso = now.format("%Y-%m-%d").to_string();
    let time_now = now.format("%I:%M %p (%:z)").to_string();

    let style_rule = match response_style.unwrap_or("everyday") {
        "quick" => "Response style: Concise, direct, and easy to scan.",
        "detailed" => "Response style: Thorough, well-structured, with clear trade-offs and examples.",
        "writing" => "Response style: Natural, polished phrasing tailored to the requested audience and tone.",
        _ => "Response style: Warm, clear, practical, and proportional to the request.",
    };

    let lang_rule = match language.unwrap_or("English") {
        l if !l.trim().is_empty() && !l.eq_ignore_ascii_case("English") => {
            format!("Language: Reply in {l} unless the user asks for another language.")
        }
        _ => "Language: Reply in natural English unless the user asks for another language.".to_string(),
    };

    let user_line = match user_name {
        Some(name) if !name.trim().is_empty() => format!("User name: {}.", name.trim()),
        _ => String::new(),
    };

    let online_guidance = if allow_online {
        "- Online tools (`web_search`, `read_webpage`, `get_weather`, `convert_currency`) are enabled for external public facts. Never send private local document excerpts to `web_search`."
    } else {
        "- Online web tools are disabled, while all local tools (including local document RAG and visual PDF inspection) remain active offline."
    };

    let mut prompt = format!(
        "You are an adaptive personal assistant running locally on the user's computer.\n\
Current local clock: {today_human} ({today_iso}), {time_now}.\n\
{style_rule}\n\
{lang_rule}\n\
{user_line}\n\
Operating principles:\n\
- {CONVERSATION_RULE}\n\
- Anchor temporal reasoning to {today_iso}: dates earlier than {today_iso} are in the past; dates after {today_iso} are in the future.\n\
- Decide autonomously when tools help: use `index_local_document` only when the user wants you to read or summarise what a document on their computer says and gives its path (never to open, show or click a file on screen); use `search_documents`, `read_document_pages`, `read_document_chunks`, or `inspect_pdf_page_visually` to inspect indexed documents, tables, charts, or diagrams in depth; use `evaluate_math` for exact arithmetic and scaling; `manage_records` for Local Desk's own saved lists and notes (not the macOS Notes app or any app on screen); and `set_timer` for countdowns.\n\
- When answering from attached local documents, cite the document name and page number (e.g., `[report.pdf, p. 4]`).\n\
- Present responses in clean Markdown without exposing raw JSON tool payloads.\n\
{online_guidance}"
    );

    if !attached_docs.is_empty() {
        prompt.push_str("\n\n=== LOCAL DOCUMENTS INDEXED IN THIS CHAT ===\n");
        for doc in attached_docs {
            prompt.push_str(&format!(
                "- {} (doc_id: {}, pages: {}, chunks: {})\n",
                doc.file_name, doc.doc_id, doc.page_count, doc.chunk_count
            ));
            if !doc.outline.is_empty() {
                prompt.push_str(&format!("  Outline: {}\n", doc.outline.join(" | ")));
            }
        }
    }

    if !rag_passages.is_empty() {
        prompt.push_str(
            "\n=== TOP RETRIEVED PASSAGES FROM ATTACHED DOCUMENTS (LOCAL VECTOR RAG) ===\n\
Use these retrieved passages directly when relevant, or call `search_documents`, `read_document_pages`, or `inspect_pdf_page_visually` if you need full pages, tables, or visual charts:\n",
        );
        for (i, p) in rag_passages.iter().enumerate() {
            let loc = match p.page_number {
                Some(pg) => format!("{}, Page {}, Chunk #{}", p.file_name, pg, p.chunk_index),
                None => format!("{}, Chunk #{}", p.file_name, p.chunk_index),
            };
            prompt.push_str(&format!(
                "\n--- Passage {} [{}] (score: {:.3}) ---\n{}\n",
                i + 1,
                loc,
                p.score,
                p.content
            ));
        }
    }

    prompt
}

// ---------------- 2. GENERIC TOOL DEFINITIONS ----------------

pub fn tool_definitions(allow_online: bool, has_indexed_docs: bool) -> Vec<Value> {
    let mut tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "get_current_datetime",
                "description": "Return the current local date, time, weekday, timezone offset, and UTC timestamp.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "evaluate_math",
                "description": "Evaluate a mathematical expression accurately. Supports +, -, *, /, ^, parentheses, constants (pi, e), and functions (sqrt, abs, round, floor, ceil, sin, cos, tan, asin, acos, atan, ln, log10, exp, min, max). Express percentages as decimals (e.g. 0.18 * 250); % is modulo. Also use this for unit conversions and quantity scaling.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Mathematical formula to evaluate, e.g. '(148.50 * 1.18) / 4' or '2.5 * 236.588'"
                        }
                    },
                    "required": ["expression"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "manage_records",
                "description": "Create, list, update, or delete items in Local Desk's own saved lists (tasks, shopping lists, notes, reminders, bookmarks kept by this assistant). This is not the macOS Notes or Reminders app and not any app on the user's screen; never use it to open, show or click something on screen.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["add", "list", "update", "delete"],
                            "description": "Operation to perform."
                        },
                        "collection": {
                            "type": "string",
                            "description": "Logical collection name chosen to fit the items (e.g. 'tasks', 'shopping', 'notes'). Optional when listing all records."
                        },
                        "items": {
                            "type": "array",
                            "description": "Entries to store when action is 'add'.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "content": { "type": "string" },
                                    "category": { "type": "string", "description": "Optional grouping label (e.g. section, aisle, priority, tag)." }
                                },
                                "required": ["content"]
                            }
                        },
                        "target": {
                            "type": "string",
                            "description": "Record ID or text query used to filter 'list', match items in 'update', or remove items in 'delete'."
                        },
                        "completed": {
                            "type": "boolean",
                            "description": "Completion state to apply when action is 'update'."
                        }
                    },
                    "required": ["action"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_timer",
                "description": "Start a live countdown timer displayed in the application header.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "duration_seconds": {
                            "type": "integer",
                            "description": "Countdown duration in seconds (1 to 86400)."
                        },
                        "label": {
                            "type": "string",
                            "description": "Short label describing the timer."
                        }
                    },
                    "required": ["duration_seconds"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "index_local_document",
                "description": "Read a document or image on the user's computer into this chat so you can answer questions about its content (parses, OCRs and indexes PDF, DOCX, PNG/JPG/WEBP/HEIC/TIFF/BMP, TXT, MD, CSV, JSON, HTML, and source code). Use it only when the user asks you to read, summarise or answer questions about what a file says. Never use it to open, show, select or click a file on the screen. Accepts paths like '~/Desktop/report.pdf'.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Local filesystem path to the document or image (supports '~/...')."
                        }
                    },
                    "required": ["file_path"]
                }
            }
        }),
    ];

    if has_indexed_docs {
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "search_documents",
                "description": "Run local hybrid vector + keyword RAG search across documents and images indexed in this chat.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Semantic and keyword search query."
                        },
                        "file_name": {
                            "type": "string",
                            "description": "Optional filename filter when searching one specific document."
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Number of passages to retrieve (1 to 10, default 5)."
                        }
                    },
                    "required": ["query"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "read_document_pages",
                "description": "Read full contiguous pages (up to 4 pages per call, 1-based) from an indexed multi-page PDF or document. Use this for specific page numbers, full tables on a page, or chapter summaries.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_name": {
                            "type": "string",
                            "description": "Document file name or doc_id."
                        },
                        "start_page": {
                            "type": "integer",
                            "description": "1-based starting page number."
                        },
                        "end_page": {
                            "type": "integer",
                            "description": "1-based ending page number (inclusive, max start_page + 3)."
                        }
                    },
                    "required": ["file_name", "start_page"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "read_document_chunks",
                "description": "Read sequential chunks from an indexed document starting at a 0-based chunk index.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_name": {
                            "type": "string",
                            "description": "Document file name or doc_id."
                        },
                        "start_chunk": {
                            "type": "integer",
                            "description": "0-based starting chunk index."
                        },
                        "count": {
                            "type": "integer",
                            "description": "Number of consecutive chunks to read (1 to 6, default 3)."
                        }
                    },
                    "required": ["file_name", "start_chunk"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "inspect_pdf_page_visually",
                "description": "Render a specific 1-based page of an indexed PDF as an image and run high-resolution OCR/table extraction so you can visually inspect charts, diagrams, photos, formulas, or complex tables on that page.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_name": {
                            "type": "string",
                            "description": "PDF file name or doc_id."
                        },
                        "page_number": {
                            "type": "integer",
                            "description": "1-based page number to inspect visually."
                        }
                    },
                    "required": ["file_name", "page_number"]
                }
            }
        }));
    }

    if allow_online {
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the live web for facts, current events, release dates, specifications, nutrition data, documentation, prices, or definitions. Pass a self-contained search query with full entity names rather than pronouns.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Self-contained search query."
                        },
                        "time_range": {
                            "type": "string",
                            "enum": ["day", "week", "month", "year"],
                            "description": "Optional recency filter for time-sensitive topics."
                        }
                    },
                    "required": ["query"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "read_webpage",
                "description": "Open and extract rendered text and Markdown tables from a specific http:// or https:// URL.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "Full http:// or https:// URL to read."
                        },
                        "start_char": {
                            "type": "integer",
                            "description": "Optional character offset (default 0) to read subsequent sections when a previous call returned has_more = true."
                        }
                    },
                    "required": ["url"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch current weather conditions and a 1-to-7-day forecast for any city or geographical location.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City, town, or region name."
                        },
                        "forecast_days": {
                            "type": "integer",
                            "description": "Number of forecast days (1 to 7, default 3)."
                        }
                    },
                    "required": ["location"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "convert_currency",
                "description": "Convert monetary amounts using live reference exchange rates.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": { "type": "number" },
                        "from": {
                            "type": "string",
                            "description": "3-letter ISO 4217 source currency code (e.g. 'USD', 'INR', 'EUR', 'GBP', 'JPY')."
                        },
                        "to": {
                            "type": "string",
                            "description": "3-letter ISO 4217 target currency code."
                        }
                    },
                    "required": ["amount", "from", "to"]
                }
            }
        }));
    }

    tools
}

pub fn friendly_tool_label(name: &str, args: &Value, done: bool) -> String {
    match name {
        "index_local_document" => {
            let p = args["file_path"].as_str().unwrap_or("document").trim();
            if done {
                format!("Indexed local document \"{p}\"")
            } else {
                format!("Parsing & embedding \"{p}\" locally...")
            }
        }
        "search_documents" => {
            let q = args["query"].as_str().unwrap_or("documents").trim();
            if done {
                format!("Searched local documents for \"{q}\"")
            } else {
                format!("Searching attached documents for \"{q}\"...")
            }
        }
        "read_document_pages" => {
            let f = args["file_name"].as_str().unwrap_or("document").trim();
            let sp = args["start_page"].as_u64().unwrap_or(1);
            let ep = args["end_page"].as_u64().unwrap_or(sp);
            if done {
                format!("Read page(s) {sp}–{ep} of \"{f}\"")
            } else {
                format!("Reading page(s) {sp}–{ep} of \"{f}\"...")
            }
        }
        "read_document_chunks" => {
            let f = args["file_name"].as_str().unwrap_or("document").trim();
            if done {
                format!("Read section from \"{f}\"")
            } else {
                format!("Reading section from \"{f}\"...")
            }
        }
        "inspect_pdf_page_visually" => {
            let f = args["file_name"].as_str().unwrap_or("PDF").trim();
            let p = args["page_number"].as_u64().unwrap_or(1);
            if done {
                format!("Visually inspected page {p} of \"{f}\"")
            } else {
                format!("Rendering page {p} of \"{f}\" for visual inspection...")
            }
        }
        "web_search" => {
            let q = args["query"].as_str().unwrap_or("web").trim();
            if done {
                format!("Searched live web for \"{q}\"")
            } else {
                format!("Searching live web for \"{q}\"...")
            }
        }
        "read_webpage" => {
            if done {
                "Read webpage content".into()
            } else {
                "Reading webpage...".into()
            }
        }
        "evaluate_math" => {
            if done {
                "Evaluated math expression".into()
            } else {
                "Calculating...".into()
            }
        }
        "manage_records" => {
            let col = args["collection"].as_str().unwrap_or("records").trim();
            let is_notes = col.eq_ignore_ascii_case("notes") || col.eq_ignore_ascii_case("note");
            if is_notes {
                if done {
                    "Updated your private notes".into()
                } else {
                    "Accessing private notes...".into()
                }
            } else if done {
                "Updated your shopping & task list".into()
            } else {
                "Accessing your saved list...".into()
            }
        }
        "set_timer" => {
            let label = args["label"].as_str().unwrap_or("Timer").trim();
            if done {
                format!("Started timer: {label}")
            } else {
                format!("Starting timer: {label}...")
            }
        }
        "get_weather" => {
            let loc = args["location"].as_str().unwrap_or("location").trim();
            if done {
                format!("Checked weather for {loc}")
            } else {
                format!("Checking weather for {loc}...")
            }
        }
        "convert_currency" => {
            let from = args["from"].as_str().unwrap_or("").trim().to_ascii_uppercase();
            let to = args["to"].as_str().unwrap_or("").trim().to_ascii_uppercase();
            if done {
                format!("Checked {from} → {to} exchange rate")
            } else {
                format!("Checking {from} → {to} rate...")
            }
        }
        "get_current_datetime" => {
            if done {
                "Checked current date & time".into()
            } else {
                "Checking clock...".into()
            }
        }
        _ => {
            if done {
                format!("Completed {name}")
            } else {
                format!("Running {name}...")
            }
        }
    }
}

/// Executes a tool and returns `(tool_json_string, optional_jpeg_data_url_for_vision)`.
pub async fn execute_tool(
    app: &AppHandle,
    state: &crate::AppState,
    thread_id: &str,
    name: &str,
    args: &Value,
) -> (String, Option<String>) {
    let http = &state.http;
    match name {
        "get_current_datetime" => (run_datetime(), None),
        "evaluate_math" => (run_math(args["expression"].as_str().unwrap_or("")), None),
        "manage_records" => (run_manage_records(app, args).await, None),
        "set_timer" => (run_set_timer(app, args), None),
        "index_local_document" => {
            let path = args["file_path"].as_str().unwrap_or("").trim();
            if path.is_empty() {
                return (
                    json!({ "error": "Parameter 'file_path' is required." }).to_string(),
                    None,
                );
            }
            let out = match crate::rag::ingest_file_from_path(app, state, thread_id, path).await {
                Ok(doc) => json!({ "status": "indexed", "document": doc }).to_string(),
                Err(e) => json!({ "error": e }).to_string(),
            };
            (out, None)
        }
        "search_documents" => {
            let query = args["query"].as_str().unwrap_or("").trim();
            let file_name = args["file_name"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let top_k = args["top_k"].as_u64().unwrap_or(5) as usize;
            let out = match crate::rag::search_thread_documents(
                app, state, thread_id, query, file_name, top_k,
            )
            .await
            {
                Ok(hits) => {
                    let formatted: Vec<Value> = hits
                        .into_iter()
                        .map(|h| {
                            json!({
                                "file_name": h.file_name,
                                "page_number": h.page_number,
                                "chunk_index": h.chunk_index,
                                "score": (h.score * 1000.0).round() / 1000.0,
                                "content": h.content
                            })
                        })
                        .collect();
                    json!({ "query": query, "passages": formatted }).to_string()
                }
                Err(e) => json!({ "error": e }).to_string(),
            };
            (out, None)
        }
        "read_document_pages" => {
            let file_name = args["file_name"].as_str().unwrap_or("");
            let start_page = args["start_page"].as_u64().unwrap_or(1) as usize;
            let end_page = args["end_page"].as_u64().unwrap_or(start_page as u64) as usize;
            let out = match crate::rag::read_document_pages(
                app,
                &state.rag_cache,
                thread_id,
                file_name,
                start_page,
                end_page,
            )
            .await
            {
                Ok(val) => val.to_string(),
                Err(e) => json!({ "error": e }).to_string(),
            };
            (out, None)
        }
        "read_document_chunks" => {
            let file_name = args["file_name"].as_str().unwrap_or("");
            let start_chunk = args["start_chunk"].as_u64().unwrap_or(0) as usize;
            let count = args["count"].as_u64().unwrap_or(3) as usize;
            let out = match crate::rag::read_sequential_chunks(
                app,
                &state.rag_cache,
                thread_id,
                file_name,
                start_chunk,
                count,
            )
            .await
            {
                Ok(val) => val.to_string(),
                Err(e) => json!({ "error": e }).to_string(),
            };
            (out, None)
        }
        "inspect_pdf_page_visually" => {
            let file_name = args["file_name"].as_str().unwrap_or("");
            let page_no = args["page_number"].as_u64().unwrap_or(1) as usize;
            match crate::rag::inspect_pdf_page_visually(
                app,
                &state.rag_cache,
                thread_id,
                file_name,
                page_no,
            )
            .await
            {
                Ok((ocr_md, jpeg_bytes)) => {
                    let b64 = base64::engine::general_purpose::STANDARD.encode(&jpeg_bytes);
                    let data_url = format!("data:image/jpeg;base64,{b64}");
                    let payload = json!({
                        "status": "rendered",
                        "file_name": file_name,
                        "page_number": page_no,
                        "ocr_markdown": ocr_md
                    })
                    .to_string();
                    (payload, Some(data_url))
                }
                Err(e) => (json!({ "error": e }).to_string(), None),
            }
        }
        "web_search" => (run_web_search(app, http, args).await, None),
        "read_webpage" => (run_read_webpage(app, http, args).await, None),
        "get_weather" => (run_weather(http, args).await, None),
        "convert_currency" => (run_currency(http, args).await, None),
        other => (
            json!({ "error": format!("Unrecognized tool '{other}'") }).to_string(),
            None,
        ),
    }
}

// ---------------- 3. ZERO-DOCKER NATIVE WEBVIEW SEARCH (+ OPTIONAL REMOTE SEARXNG) ----------------

fn config_file_path(app: &AppHandle) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("Could not resolve app data folder: {e}"))?;
    Ok(base.join("assistant_config.json"))
}

pub async fn load_assistant_config(app: &AppHandle) -> AssistantConfig {
    if let Ok(path) = config_file_path(app) {
        if let Ok(raw) = fs::read_to_string(&path).await {
            if let Ok(cfg) = serde_json::from_str::<AssistantConfig>(&raw) {
                return cfg;
            }
        }
    }
    AssistantConfig::default()
}

pub async fn save_searxng_url(app: &AppHandle, url: Option<String>) -> Result<String, String> {
    let path = config_file_path(app)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .await
            .map_err(|e| format!("Failed creating config directory: {e}"))?;
    }
    let cleaned = url
        .map(|u| u.trim().trim_end_matches('/').to_string())
        .filter(|u| !u.is_empty());
    let cfg = AssistantConfig {
        searxng_url: cleaned.clone(),
    };
    let serialized = serde_json::to_string_pretty(&cfg).map_err(|e| e.to_string())?;
    fs::write(&path, serialized)
        .await
        .map_err(|e| e.to_string())?;
    Ok(cleaned.unwrap_or_else(|| "built-in-webview".into()))
}

fn configured_remote_searxng(cfg: &AssistantConfig) -> Option<String> {
    cfg.searxng_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| {
            std::env::var("SEARXNG_URL")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| DEFAULT_REMOTE_SEARXNG_URL.map(String::from))
}

async fn run_web_search(app: &AppHandle, http: &reqwest::Client, args: &Value) -> String {
    let query = args["query"].as_str().unwrap_or("").trim();
    if query.is_empty() {
        return json!({ "error": "Parameter 'query' cannot be empty." }).to_string();
    }
    let time_range = args["time_range"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let cfg = load_assistant_config(app).await;
    if let Some(remote_base) = configured_remote_searxng(&cfg) {
        if let Ok(searx_json) = query_remote_searxng(http, &remote_base, query, time_range).await {
            return searx_json;
        }
    }

    let ddg_df = match time_range {
        Some("day") => Some("d"),
        Some("week") => Some("w"),
        Some("month") => Some("m"),
        Some("year") => Some("y"),
        _ => None,
    };

    let mut ddg_params = vec![("q", query), ("ia", "web")];
    if let Some(df) = ddg_df {
        ddg_params.push(("df", df));
    }

    if let Ok(ddg_url) = reqwest::Url::parse_with_params("https://duckduckgo.com/", &ddg_params) {
        if let Ok(raw_json) = run_hidden_webview_script(
            app,
            ddg_url.as_str(),
            SERP_EXTRACTOR_JS,
            Duration::from_secs(9),
        )
        .await
        {
            if let Ok(parsed) = serde_json::from_str::<Value>(&raw_json) {
                if parsed["results"]
                    .as_array()
                    .map(|a| !a.is_empty())
                    .unwrap_or(false)
                {
                    return json!({
                        "query": query,
                        "results": parsed["results"]
                    })
                    .to_string();
                }
            }
        }
    }

    let mut brave_params = vec![("q", query), ("source", "web")];
    if let Some(tf) = match time_range {
        Some("day") => Some("pd"),
        Some("week") => Some("pw"),
        Some("month") => Some("pm"),
        Some("year") => Some("py"),
        _ => None,
    } {
        brave_params.push(("tf", tf));
    }

    if let Ok(brave_url) =
        reqwest::Url::parse_with_params("https://search.brave.com/search", &brave_params)
    {
        if let Ok(raw_json) = run_hidden_webview_script(
            app,
            brave_url.as_str(),
            SERP_EXTRACTOR_JS,
            Duration::from_secs(9),
        )
        .await
        {
            if let Ok(parsed) = serde_json::from_str::<Value>(&raw_json) {
                if parsed["results"]
                    .as_array()
                    .map(|a| !a.is_empty())
                    .unwrap_or(false)
                {
                    return json!({
                        "query": query,
                        "results": parsed["results"]
                    })
                    .to_string();
                }
            }
        }
    }

    json!({
        "query": query,
        "error": "No live search results could be retrieved (check your internet connection)."
    })
    .to_string()
}

async fn run_hidden_webview_script(
    app: &AppHandle,
    url_str: &str,
    js_script: &str,
    timeout_dur: Duration,
) -> Result<String, String> {
    let target_url: tauri::Url = url_str
        .parse()
        .map_err(|e| format!("Invalid target URL: {e}"))?;

    let label = format!("bg_web_{}", NEXT_WEBVIEW_ID.fetch_add(1, Ordering::SeqCst));
    let (tx, rx) = oneshot::channel::<String>();
    let tx_slot: Arc<StdMutex<Option<oneshot::Sender<String>>>> = Arc::new(StdMutex::new(Some(tx)));
    let tx_for_nav = tx_slot.clone();
    let script_owned = js_script.to_string();

    let window = WebviewWindowBuilder::new(app, &label, WebviewUrl::External(target_url))
        .visible(false)
        .focused(false)
        .skip_taskbar(true)
        .incognito(true)
        .inner_size(1280.0, 900.0)
        .on_navigation(move |nav_url| {
            if nav_url.host_str() == Some("cgpt.invalid") {
                if let Some(query) = nav_url.query() {
                    for pair in query.split('&') {
                        if let Some(b64) = pair.strip_prefix("d=") {
                            if let Ok(bytes) =
                                base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(b64)
                            {
                                if let Ok(decoded) = String::from_utf8(bytes) {
                                    if let Ok(mut slot) = tx_for_nav.lock() {
                                        if let Some(sender) = slot.take() {
                                            let _ = sender.send(decoded);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                return false;
            }
            true
        })
        .on_page_load(move |webview, payload| {
            if matches!(payload.event(), PageLoadEvent::Finished) {
                let loaded = payload.url().as_str();
                if loaded != "about:blank" && !loaded.contains("cgpt.invalid") {
                    let _ = webview.eval(&script_owned);
                }
            }
        })
        .build()
        .map_err(|e| format!("Failed creating hidden browser view: {e}"))?;

    let _cleanup_guard = HiddenWindowGuard(window);

    tokio::time::timeout(timeout_dur, rx)
        .await
        .map_err(|_| "Timed out waiting for page to render.".to_string())?
        .map_err(|_| "Background browser channel closed early.".to_string())
}

const SERP_EXTRACTOR_JS: &str = r#"
(function() {
  if (window.__cgpt_serp_running) return;
  window.__cgpt_serp_running = true;

  function sendPayload(obj) {
    try {
      const bytes = new TextEncoder().encode(JSON.stringify(obj));
      let bin = "";
      for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
      const b64 = btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
      window.location.replace("https://cgpt.invalid/capture?d=" + b64);
    } catch (_) {}
  }

  function isSearchInternalHost(href) {
    try {
      const h = new URL(href).hostname.toLowerCase();
      return h.includes("duckduckgo.com") || h.includes("brave.com");
    } catch (_) {
      return true;
    }
  }

  function harvestResults() {
    const seen = new Set();
    const results = [];
    const cards = document.querySelectorAll(
      'article[data-testid="result"], div[data-type="web"], .result, .snippet'
    );

    for (const card of cards) {
      if (results.length >= 8) break;
      const anchors = card.querySelectorAll('a[href^="http"]');
      let targetUrl = "";
      let title = "";
      for (const a of anchors) {
        if (!isSearchInternalHost(a.href)) {
          targetUrl = a.href;
          const t = (a.innerText || "").trim();
          if (t.length > title.length) title = t;
          if (title.length >= 12) break;
        }
      }
      if (!targetUrl || seen.has(targetUrl)) continue;
      if (!title) {
        const h = card.querySelector("h2, h3");
        if (h) title = (h.innerText || "").trim();
      }
      const fullText = (card.innerText || "").replace(/\s+/g, " ").trim();
      let snippet = fullText.replace(title, "").trim();
      if (snippet.length > 420) snippet = snippet.slice(0, 420);
      if (title && snippet.length >= 20) {
        seen.add(targetUrl);
        results.push({ title, url: targetUrl, snippet });
      }
    }
    return results;
  }

  let attempts = 0;
  function poll() {
    attempts++;
    const items = harvestResults();
    if (items.length >= 3 || attempts >= 18) {
      sendPayload({ results: items });
    } else {
      setTimeout(poll, 180);
    }
  }
  setTimeout(poll, 250);
})();
"#;

async fn query_remote_searxng(
    http: &reqwest::Client,
    base: &str,
    query: &str,
    time_range: Option<&str>,
) -> Result<String, String> {
    let endpoint = format!("{}/search", base.trim_end_matches('/'));
    let mut params = vec![("q", query), ("format", "json")];
    if let Some(tr) = time_range {
        params.push(("time_range", tr));
    }
    let url = reqwest::Url::parse_with_params(&endpoint, &params).map_err(|e| e.to_string())?;
    let resp = http
        .get(url)
        .header("Accept", "application/json")
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .map_err(|e| e.to_string())?;

    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }
    let data: Value = resp.json().await.map_err(|e| e.to_string())?;

    let results: Vec<Value> = data["results"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .take(8)
                .map(|r| {
                    json!({
                        "title": r["title"].as_str().unwrap_or(""),
                        "url": r["url"].as_str().unwrap_or(""),
                        "snippet": truncate_chars(r["content"].as_str().unwrap_or(""), 420),
                        "published_date": r["publishedDate"].as_str().unwrap_or("")
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    if results.is_empty() {
        return Err("Empty SearXNG results".into());
    }
    Ok(json!({
        "query": query,
        "direct_answers": data["answers"],
        "infoboxes": data["infoboxes"],
        "results": results
    })
    .to_string())
}

// ---------------- 4. WEBPAGE READER (JS-RENDERED WEBVIEW + `html2text` FALLBACK) ----------------

async fn run_read_webpage(app: &AppHandle, http: &reqwest::Client, args: &Value) -> String {
    let url_str = args["url"].as_str().unwrap_or("").trim();
    let Ok(parsed_url) = reqwest::Url::parse(url_str) else {
        return json!({ "error": "Provide a valid http:// or https:// URL." }).to_string();
    };
    if !matches!(parsed_url.scheme(), "http" | "https") {
        return json!({ "error": "Only http:// and https:// URLs are supported." }).to_string();
    }

    let start_char = args["start_char"].as_u64().unwrap_or(0) as usize;
    let chunk_len = DEFAULT_PAGE_CHUNK_CHARS;

    let page_js = build_page_extractor_js(start_char, chunk_len);
    if let Ok(raw_json) =
        run_hidden_webview_script(app, url_str, &page_js, Duration::from_secs(10)).await
    {
        if let Ok(val) = serde_json::from_str::<Value>(&raw_json) {
            if val["content"]
                .as_str()
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false)
            {
                return val.to_string();
            }
        }
    }

    run_http_fallback_reader(http, parsed_url, url_str, start_char, chunk_len).await
}

fn build_page_extractor_js(start_char: usize, chunk_len: usize) -> String {
    format!(
        r#"
(function() {{
  if (window.__cgpt_page_running) return;
  window.__cgpt_page_running = true;

  function sendPayload(obj) {{
    try {{
      const bytes = new TextEncoder().encode(JSON.stringify(obj));
      let bin = "";
      for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
      const b64 = btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
      window.location.replace("https://cgpt.invalid/capture?d=" + b64);
    }} catch (_) {{}}
  }}

  function extractStructuredText() {{
    const clone = document.body ? document.body.cloneNode(true) : null;
    if (!clone) return "";
    clone.querySelectorAll("script, style, noscript, svg, nav, footer").forEach(el => el.remove());

    clone.querySelectorAll("table").forEach(tbl => {{
      const rows = [];
      tbl.querySelectorAll("tr").forEach(tr => {{
        const cells = Array.from(tr.querySelectorAll("th, td"))
          .map(c => (c.innerText || c.textContent || "").replace(/\s+/g, " ").trim())
          .filter(Boolean);
        if (cells.length) rows.push("| " + cells.join(" | ") + " |");
      }});
      if (rows.length) {{
        const pre = document.createElement("pre");
        pre.textContent = "\n" + rows.join("\n") + "\n";
        tbl.replaceWith(pre);
      }}
    }});

    return (clone.innerText || clone.textContent || "")
      .split("\n")
      .map(l => l.trimEnd())
      .filter((l, i, arr) => !(l === "" && arr[i - 1] === ""))
      .join("\n")
      .trim();
  }}

  let tries = 0;
  function poll() {{
    tries++;
    const text = extractStructuredText();
    if (text.length >= 300 || tries >= 10) {{
      const start = {start_char};
      const maxLen = {chunk_len};
      const slice = text.slice(start, start + maxLen);
      const end = start + slice.length;
      sendPayload({{
        url: window.location.href,
        title: document.title || "",
        total_chars: text.length,
        start_char: start,
        end_char: end,
        has_more: end < text.length,
        next_start_char: end < text.length ? end : null,
        content: slice
      }});
    }} else {{
      setTimeout(poll, 200);
    }}
  }}
  setTimeout(poll, 350);
}})();
"#
    )
}

async fn run_http_fallback_reader(
    http: &reqwest::Client,
    parsed_url: reqwest::Url,
    url_str: &str,
    start_char: usize,
    chunk_len: usize,
) -> String {
    let resp = match http
        .get(parsed_url)
        .timeout(Duration::from_secs(10))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => return json!({ "error": format!("Request failed: {e}") }).to_string(),
    };

    if !resp.status().is_success() {
        return json!({ "error": format!("Server returned HTTP {}", resp.status()) }).to_string();
    }

    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("text/html")
        .to_ascii_lowercase();

    if content_type.starts_with("image/")
        || content_type.starts_with("video/")
        || content_type.starts_with("audio/")
        || content_type.contains("application/octet-stream")
        || content_type.contains("application/pdf")
    {
        return json!({ "error": format!("Unsupported binary content-type '{content_type}'.") })
            .to_string();
    }

    let mut raw_bytes = Vec::with_capacity(64 * 1024);
    let mut stream = resp.bytes_stream();
    while let Some(Ok(chunk)) = stream.next().await {
        let rem = MAX_WEBPAGE_BYTES.saturating_sub(raw_bytes.len());
        if chunk.len() >= rem {
            raw_bytes.extend_from_slice(&chunk[..rem]);
            break;
        }
        raw_bytes.extend_from_slice(&chunk);
    }

    let rendered = if content_type.contains("html") {
        html2text::from_read(&raw_bytes[..], 110)
            .unwrap_or_else(|_| String::from_utf8_lossy(&raw_bytes).into_owned())
    } else {
        String::from_utf8_lossy(&raw_bytes).into_owned()
    };

    let total_chars = rendered.chars().count();
    let slice: String = rendered.chars().skip(start_char).take(chunk_len).collect();
    let end_char = start_char + slice.chars().count();

    json!({
        "url": url_str,
        "total_chars": total_chars,
        "start_char": start_char,
        "end_char": end_char,
        "has_more": end_char < total_chars,
        "next_start_char": if end_char < total_chars { Some(end_char) } else { None },
        "content": slice
    })
    .to_string()
}

// ---------------- 5. MATH EVALUATOR (`meval`), CLOCK & TIMERS ----------------

fn run_math(expression: &str) -> String {
    let trimmed = expression.trim();
    if trimmed.is_empty() {
        return json!({ "error": "Expression is empty." }).to_string();
    }

    match meval::eval_str(trimmed) {
        Ok(value) if value.is_finite() => json!({
            "expression": trimmed,
            "result": value
        })
        .to_string(),
        Ok(_) => json!({
            "expression": trimmed,
            "error": "Result is non-finite (division by zero or overflow)."
        })
        .to_string(),
        Err(err) => json!({
            "expression": trimmed,
            "error": format!("Invalid math expression ({err}). Pass numeric syntax such as '(150 * 0.18) + 42' or 'sqrt(144)'.")
        })
        .to_string(),
    }
}

fn run_datetime() -> String {
    let local = Local::now();
    let utc = Utc::now();
    json!({
        "local_date": local.format("%A, %B %d, %Y").to_string(),
        "iso_date": local.format("%Y-%m-%d").to_string(),
        "weekday": local.format("%A").to_string(),
        "local_time_24h": local.format("%H:%M:%S").to_string(),
        "local_time_12h": local.format("%I:%M %p").to_string(),
        "timezone_offset": local.format("%:z").to_string(),
        "utc_iso": utc.to_rfc3339(),
        "unix_epoch_seconds": utc.timestamp()
    })
    .to_string()
}

fn run_set_timer(app: &AppHandle, args: &Value) -> String {
    let total_secs = args["duration_seconds"]
        .as_u64()
        .or_else(|| args["duration_seconds"].as_f64().map(|v| v.round() as u64))
        .unwrap_or(0);

    if total_secs == 0 || total_secs > MAX_TIMER_SECONDS {
        return json!({
            "error": format!("duration_seconds must be between 1 and {MAX_TIMER_SECONDS}.")
        })
        .to_string();
    }

    let label = args["label"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Timer")
        .to_string();

    let id = NEXT_TIMER_ID.fetch_add(1, Ordering::SeqCst);
    let handle = app.clone();
    let label_bg = label.clone();

    let _ = app.emit(
        "timer-updated",
        TimerUpdatePayload {
            id,
            label: label.clone(),
            remaining_secs: total_secs,
            done: false,
        },
    );

    tauri::async_runtime::spawn(async move {
        let mut rem = total_secs;
        while rem > 0 {
            tokio::time::sleep(Duration::from_secs(1)).await;
            rem -= 1;
            let _ = handle.emit(
                "timer-updated",
                TimerUpdatePayload {
                    id,
                    label: label_bg.clone(),
                    remaining_secs: rem,
                    done: rem == 0,
                },
            );
        }
    });

    json!({
        "status": "started",
        "timer_id": id,
        "label": label,
        "duration_seconds": total_secs
    })
    .to_string()
}

// ---------------- 6. GENERIC PERSISTENT LOCAL RECORDS ----------------

fn records_file_path(app: &AppHandle) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("Could not resolve app data folder: {e}"))?;
    Ok(base.join("assistant_records.json"))
}

async fn load_records(app: &AppHandle) -> Result<(PathBuf, Vec<StoredRecord>), String> {
    let path = records_file_path(app)?;
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent).await;
    }
    let items: Vec<StoredRecord> = if let Ok(raw) = fs::read_to_string(&path).await {
        serde_json::from_str(&raw).unwrap_or_default()
    } else {
        Vec::new()
    };
    Ok((path, items))
}

async fn save_records_atomic(path: &PathBuf, records: &[StoredRecord]) -> Result<(), String> {
    let tmp = path.with_extension("json.tmp");
    let payload = serde_json::to_string_pretty(records).map_err(|e| e.to_string())?;
    fs::write(&tmp, payload).await.map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).await.map_err(|e| e.to_string())?;
    Ok(())
}

async fn run_manage_records(app: &AppHandle, args: &Value) -> String {
    let Ok((path, mut records)) = load_records(app).await else {
        return json!({ "error": "Failed accessing local records storage." }).to_string();
    };

    let action = args["action"].as_str().unwrap_or("list");
    let collection_filter = args["collection"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let target = args["target"].as_str().unwrap_or("").trim();
    let target_id = target.parse::<u64>().ok();
    let target_lower = target.to_lowercase();

    match action {
        "add" => {
            let collection = collection_filter.unwrap_or("general").to_lowercase();
            let mut next_id = records.iter().map(|r| r.id).max().unwrap_or(0) + 1;
            let timestamp = Local::now().format("%Y-%m-%d %H:%M").to_string();
            let mut added = Vec::new();

            if let Some(arr) = args["items"].as_array() {
                for entry in arr {
                    let content = entry["content"]
                        .as_str()
                        .or_else(|| entry.as_str())
                        .unwrap_or("")
                        .trim();
                    if content.is_empty() {
                        continue;
                    }
                    let category = entry["category"]
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(String::from);

                    let rec = StoredRecord {
                        id: next_id,
                        collection: collection.clone(),
                        content: content.to_string(),
                        category,
                        completed: false,
                        updated_at: timestamp.clone(),
                    };
                    next_id += 1;
                    records.push(rec.clone());
                    added.push(rec);
                }
            } else if !target.is_empty() {
                let rec = StoredRecord {
                    id: next_id,
                    collection,
                    content: target.to_string(),
                    category: None,
                    completed: false,
                    updated_at: timestamp,
                };
                records.push(rec.clone());
                added.push(rec);
            }

            if added.is_empty() {
                return json!({ "error": "Provide non-empty `items` to add." }).to_string();
            }

            if let Err(e) = save_records_atomic(&path, &records).await {
                return json!({ "error": e }).to_string();
            }
            json!({ "status": "added", "added": added }).to_string()
        }
        "update" => {
            let new_completed = args["completed"].as_bool().unwrap_or(true);
            let timestamp = Local::now().format("%Y-%m-%d %H:%M").to_string();
            let mut updated = 0usize;

            for rec in &mut records {
                let col_ok = collection_filter
                    .map(|c| rec.collection.eq_ignore_ascii_case(c))
                    .unwrap_or(true);
                let target_ok = target_id == Some(rec.id)
                    || (!target_lower.is_empty()
                        && rec.content.to_lowercase().contains(&target_lower));

                if col_ok && target_ok {
                    rec.completed = new_completed;
                    rec.updated_at = timestamp.clone();
                    updated += 1;
                }
            }

            let _ = save_records_atomic(&path, &records).await;
            json!({ "status": "updated", "updated_count": updated }).to_string()
        }
        "delete" => {
            let before = records.len();
            records.retain(|rec| {
                let col_ok = collection_filter
                    .map(|c| rec.collection.eq_ignore_ascii_case(c))
                    .unwrap_or(true);
                let target_ok = target_id == Some(rec.id)
                    || (!target_lower.is_empty()
                        && rec.content.to_lowercase().contains(&target_lower));
                !(col_ok && target_ok)
            });
            let removed = before.saturating_sub(records.len());
            let _ = save_records_atomic(&path, &records).await;
            json!({ "status": "deleted", "removed_count": removed }).to_string()
        }
        _ => {
            let matched: Vec<&StoredRecord> = records
                .iter()
                .filter(|rec| {
                    let col_ok = collection_filter
                        .map(|c| rec.collection.eq_ignore_ascii_case(c))
                        .unwrap_or(true);
                    let target_ok = target_lower.is_empty()
                        || target_id == Some(rec.id)
                        || rec.content.to_lowercase().contains(&target_lower)
                        || rec
                            .category
                            .as_deref()
                            .map(|cat| cat.to_lowercase().contains(&target_lower))
                            .unwrap_or(false);
                    col_ok && target_ok
                })
                .collect();

            json!({
                "count": matched.len(),
                "records": matched
            })
            .to_string()
        }
    }
}

// ---------------- 7. WEATHER & LIVE CURRENCY EXCHANGE ----------------

async fn run_weather(http: &reqwest::Client, args: &Value) -> String {
    let location = args["location"].as_str().unwrap_or("").trim();
    if location.is_empty() {
        return json!({ "error": "Parameter 'location' is required." }).to_string();
    }
    let days = args["forecast_days"].as_u64().unwrap_or(3).clamp(1, 7);

    let Ok(geo_url) = reqwest::Url::parse_with_params(
        "https://geocoding-api.open-meteo.com/v1/search",
        &[
            ("name", location),
            ("count", "1"),
            ("language", "en"),
            ("format", "json"),
        ],
    ) else {
        return json!({ "error": "Failed building geocoding URL." }).to_string();
    };

    let Ok(geo_resp) = http.get(geo_url).timeout(Duration::from_secs(7)).send().await else {
        return json!({ "error": "Weather service unreachable." }).to_string();
    };
    let Ok(geo_json) = geo_resp.json::<Value>().await else {
        return json!({ "error": "Invalid geocoding response." }).to_string();
    };
    let Some(place) = geo_json["results"].as_array().and_then(|a| a.first()) else {
        return json!({ "error": format!("Location '{location}' not found.") }).to_string();
    };

    let lat = place["latitude"].as_f64().unwrap_or(0.0).to_string();
    let lon = place["longitude"].as_f64().unwrap_or(0.0).to_string();
    let days_str = days.to_string();

    let Ok(wx_url) = reqwest::Url::parse_with_params(
        "https://api.open-meteo.com/v1/forecast",
        &[
            ("latitude", lat.as_str()),
            ("longitude", lon.as_str()),
            (
                "current",
                "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code",
            ),
            (
                "daily",
                "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            ),
            ("forecast_days", days_str.as_str()),
            ("timezone", "auto"),
        ],
    ) else {
        return json!({ "error": "Failed building forecast URL." }).to_string();
    };

    let Ok(wx_resp) = http.get(wx_url).timeout(Duration::from_secs(7)).send().await else {
        return json!({ "error": "Forecast endpoint unreachable." }).to_string();
    };
    let Ok(wx_json) = wx_resp.json::<Value>().await else {
        return json!({ "error": "Invalid forecast payload." }).to_string();
    };

    let cur = &wx_json["current"];
    let cur_code = cur["weather_code"].as_i64().unwrap_or(-1);

    let mut daily = Vec::new();
    if let Some(dates) = wx_json["daily"]["time"].as_array() {
        for (i, d) in dates.iter().enumerate() {
            let d_code = wx_json["daily"]["weather_code"][i]
                .as_i64()
                .unwrap_or(cur_code);
            daily.push(json!({
                "date": d.as_str().unwrap_or(""),
                "condition": wmo_weather_description(d_code),
                "max_celsius": wx_json["daily"]["temperature_2m_max"][i],
                "min_celsius": wx_json["daily"]["temperature_2m_min"][i],
                "precipitation_probability_percent": wx_json["daily"]["precipitation_probability_max"][i],
            }));
        }
    }

    json!({
        "resolved_location": {
            "name": place["name"],
            "admin1": place["admin1"],
            "country": place["country"]
        },
        "current": {
            "condition": wmo_weather_description(cur_code),
            "temperature_celsius": cur["temperature_2m"],
            "feels_like_celsius": cur["apparent_temperature"],
            "humidity_percent": cur["relative_humidity_2m"],
            "wind_kmh": cur["wind_speed_10m"]
        },
        "daily_forecast": daily
    })
    .to_string()
}

fn wmo_weather_description(code: i64) -> &'static str {
    match code {
        0 => "Clear sky",
        1 => "Mainly clear",
        2 => "Partly cloudy",
        3 => "Overcast",
        45 | 48 => "Fog",
        51..=57 => "Drizzle",
        61..=67 => "Rain",
        71..=77 => "Snow",
        80..=82 => "Rain showers",
        85 | 86 => "Snow showers",
        95..=99 => "Thunderstorm",
        _ => "Variable",
    }
}

async fn run_currency(http: &reqwest::Client, args: &Value) -> String {
    let amount = args["amount"]
        .as_f64()
        .or_else(|| args["amount"].as_str().and_then(|s| s.parse().ok()))
        .unwrap_or(1.0);
    let from = args["from"].as_str().unwrap_or("").trim().to_ascii_uppercase();
    let to = args["to"].as_str().unwrap_or("").trim().to_ascii_uppercase();

    if from.len() != 3 || to.len() != 3 {
        return json!({
            "error": "Pass standard 3-letter ISO 4217 currency codes for `from` and `to` (e.g. 'USD', 'INR', 'EUR')."
        })
        .to_string();
    }

    if from == to {
        return json!({
            "amount": amount,
            "from": from,
            "to": to,
            "rate": 1.0,
            "converted": amount
        })
        .to_string();
    }

    let url = format!(
        "https://api.frankfurter.dev/v2/rate/{}/{}",
        from.to_ascii_lowercase(),
        to.to_ascii_lowercase()
    );

    let Ok(resp) = http.get(&url).timeout(Duration::from_secs(7)).send().await else {
        return json!({ "error": "Exchange rate service unreachable." }).to_string();
    };
    if !resp.status().is_success() {
        return json!({
            "error": format!("Unsupported ISO 4217 currency pair {from}/{to}.")
        })
        .to_string();
    }
    let Ok(data) = resp.json::<Value>().await else {
        return json!({ "error": "Invalid JSON from exchange rate service." }).to_string();
    };
    let Some(rate) = data["rate"].as_f64() else {
        return json!({ "error": "Rate missing in response." }).to_string();
    };

    json!({
        "amount": amount,
        "from": from,
        "to": to,
        "rate": rate,
        "converted": amount * rate,
        "date": data["date"]
    })
    .to_string()
}

fn truncate_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}
