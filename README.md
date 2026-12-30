**Local Desk**
Runtime

The React frontend uses Tauri IPC for native operations: invoke calls Rust commands, while Tauri events carry download progress, sidecar state, streamed response deltas, tool activity, attachment updates, RAG progress, voice events, and timer updates. Rust owns model files, the inference and embedding processes, native screen/voice bridges, tool execution, and durable chat/RAG/record data.

At startup, the frontend requests get_initial_state and loads saved chat summaries. Rust resolves the model profile, checks that its files are present and verified, and reports download and server state. The default profile is embedded in the Rust application; remote manifest lookup is disabled (REMOTE_MANIFEST_URL is None).

Model and inference lifecycle

The default profile downloads the Gemma 4 E2B Q4_0 GGUF chat weights, optional multimodal projector (mmproj), and bge-small-en-v1.5 embedding GGUF from Hugging Face. Model data is stored under Tauri's application-local data directory in models/<model_id>. Downloads stream into a .part file, resume with HTTP range requests, and can be paused without discarding progress. After download, Rust verifies the SHA-256 digest (or GGUF header/size stamp when no digest is configured), renames the file into place, and writes a .verified stamp. Missing or stale stamps trigger re-verification on check.

Once the chat model is verified, Tauri starts the external llama-server sidecar bound to 127.0.0.1. It selects an available port starting at 38080, passes the model path, multimodal projector when present, and context limit (context_cap.max(16384)), and polls /health until ready. A verified model is started automatically on app launch. A separate llama-server embedding sidecar is started lazily on demand starting at 38081 with --embeddings and --pooling cls.

To release memory while idle, a background task checks every 20 seconds whether the sidecars have been inactive past their idle windows (180 seconds for chat, 90 seconds for embeddings). It will not unload the chat sidecar while a stream is active. When eligible, it kills the process and reports sleeping; model files remain on disk while OS RAM/GPU allocations are released. The next chat, RAG lookup, or explicit reconnect restarts the sidecar.

The Tauri bundle expects a target-specific sidecar binary corresponding to src-tauri/binaries/llama-server (for example, llama-server-aarch64-apple-darwin on Apple Silicon macOS). Binaries for other target triples must be supplied before packaging for those targets.

Chat, RAG, and tools

The frontend sends normalized conversation history and per-request settings (including optional screenContext and voiceMode) to send_chat_stream. Rust registers requests per window in ChatRequests so stopping or replacing a reply in one window does not cancel the other. History is normalized, budgeted by mode, and fitted to the context window before inference, with optional conversation digests and rag::search_thread_documents retrieval when documents are attached to the thread.

Rust forwards requests to the local server's OpenAI-compatible /v1/chat/completions endpoint, parses the SSE stream, sanitizes control/channel tags, and emits chat-stream and chat-tool-activity events. Tool execution is capped at MAX_TOOL_ROUNDS (5 rounds per request), and execute_tool returns (String, Vec<String>) so visual tool outputs (such as inspect_pdf_page_visually and attach_files_to_chat image attachments) can attach follow-up images when mmproj is present.

Rust-defined tools include get_current_datetime, evaluate_math, manage_records, set_timer, index_local_document, find_local_files, inspect_local_file, get_system_info, run_terminal_command, and attach_files_to_chat, plus search_documents, read_document_pages, read_document_chunks, and inspect_pdf_page_visually once a thread has indexed documents. When online tools are enabled, schemas also include web_search (via hidden Tauri WebView scraping or an optional configured SearXNG URL), read_webpage, get_weather, and convert_currency.

Local filesystem tools enforce $HOME containment, reject .. traversal, skip symlinks and noisy directories during walks, and classify macOS TCC failures as permission_denied. run_terminal_command applies a hard blocklist for destructive commands, auto-runs read-only inspection commands, and gates mutating or open commands behind a two-turn confirmation check keyed by thread_id and request_id.

Chat threads are stored as JSON files under the app-local data directory's chats folder, and RAG indexes/archives live under rag/<thread_id>. Writes use temporary files followed by rename. Local records (assistant_records.json) and assistant config (assistant_config.json) are also persisted in app-local data, while display name, theme, and Quick Bar/TTS toggles are stored in browser local storage.

Screen and voice bridges

The Quick Bar (quick-bar) registers a global shortcut (Alt+Space on macOS, Ctrl+Shift+Space on other platforms), positions itself on the active monitor, and can capture the active display with OCR (screen::capture_active_screen) via ScreenCaptureKit on macOS or GDI/WIC on Windows.

Voice routing tracks active STT/TTS windows and emits voice-transcript, voice-level, voice-tts-state, voice-error, and voice-barge-in. On macOS, voice.rs pairs macos_voice.m and whisper.rs (whisper-rs with Metal) for local transcription and native speech synthesis, falling back to Web Speech APIs on non-macOS targets. sanitize_text_for_speech strips Markdown, URLs, citations, code blocks, raw JSON payloads, shell snippets, and full paths before TTS.

Development

Install the locked JavaScript dependencies:

npm ci


Run the integrated desktop app in development mode:

npm run tauri -- dev


The Tauri CLI runs the configured Vite beforeDevCommand and connects the webview to http://localhost:1420. The Vite server uses a strict port, so stop any process already using 1420 before starting. Running npm run dev alone starts only the frontend; native Tauri commands and events require the desktop runtime.

For direct Rust iteration, start Vite in one terminal and run Tauri from another:

npm run dev


cd src-tauri
cargo run --no-default-features


cargo run does not invoke Tauri's beforeDevCommand; without Vite already running, the webview will not have the development frontend to load.

Build and verification

Build and type-check the frontend:

npm run build


Check the Rust application from the Tauri crate:

cd src-tauri
cargo check --no-default-features


Create a distributable Tauri build from the repository root:

npm run tauri -- build


The Tauri build runs the configured frontend build before packaging. Packaging also requires the sidecar binary for the selected target.
