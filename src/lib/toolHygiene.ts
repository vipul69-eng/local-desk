const INLINE_SHELL_CMD_RE =
  /`(?:ls|cd|mv|cp|rm|mkdir|find|fd|rg|grep|mdfind|stat|du|df|ps|lsof|scutil|defaults|brew|system_profiler|git|open|chmod|chown|sudo|curl|wget)\s[^`]+`/gi;

const FULL_UNIX_PATH_RE =
  /(?:~|\/(?:Users|System|Applications|Volumes|var|tmp|opt|etc))(?:\/[^\s`"'()[\]{},;!?]+){2,}/g;

const FULL_WIN_PATH_RE = /[A-Za-z]:\\(?:[^\\\s`"'()[\]{},;!?]+\\){2,}[^\\\s`"'()[\]{},;!?]+/g;

/** `C:\Users\x y\file`: folder names may contain spaces; the last part may not. */
const SPACED_WIN_PATH_RE = /[A-Za-z]:\\(?:[^\\\n`"<>|]+\\)+[^\\\s`"'()[\]{},;!?]+/g;

/** `\\server\share\folder\file` network paths. */
const UNC_PATH_RE = /\\\\[^\\\s`"]+(?:\\[^\\\s`"'()[\]{},;!?]+)+/g;

const EMAIL_RE = /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g;

/** Nine or more digits in a row (IDs, card or phone numbers): read out digit by digit is useless. */
const LONG_NUMBER_RE = /\b\d{9,}\b/g;

/** A Markdown table row: starts and ends with a pipe and has at least one more inside. */
const TABLE_ROW_RE = /^[ \t]*\|.*\|.*\|[ \t]*$/gm;

function basenameOfPath(rawPath: string): string {
  const trimmed = rawPath.replace(/[\\/]+$/, "");
  const parts = trimmed.split(/[\\/]/);
  return parts[parts.length - 1] || trimmed;
}

/**
 * Ensures WebView fallback TTS never speaks raw JSON tool payloads, shell commands,
 * CLI table headers, or full `/Users/...` filesystem paths.
 */
export function sanitizeSpeechTextClient(raw: string): string {
  let tableSeen = false;
  return raw
    .replace(/<\|tool_call>[\s\S]*?(?:<tool_call\|>|$)/g, " ")
    .replace(/<\|channel>[\s\S]*?(?:<channel\|>|$)/g, " ")
    .replace(/```[\s\S]*?```/g, " See the code snippet in chat. ")
    // A fence still open (reply streaming, or cut off): never read out what follows it.
    .replace(/```[\s\S]*$/, " ")
    .replace(TABLE_ROW_RE, () => {
      if (tableSeen) return " ";
      tableSeen = true;
      return " See the table in chat. ";
    })
    .replace(/\{[^{}]*"[^"]+"\s*:[\s\S]*?\}/g, " ")
    .replace(INLINE_SHELL_CMD_RE, " ")
    .replace(/`([^`]+)`/g, (_m, inner: string) => basenameOfPath(inner.trim()))
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/\[[^\]]*(?:\.pdf|\.docx|p\.\s*\d+|page\s+\d+)[^\]]*\]/gi, "")
    .replace(/https?:\/\/\S+/g, "")
    .replace(EMAIL_RE, "the email address in chat")
    .replace(UNC_PATH_RE, (m) => basenameOfPath(m))
    .replace(FULL_UNIX_PATH_RE, (m) => basenameOfPath(m))
    .replace(FULL_WIN_PATH_RE, (m) => basenameOfPath(m))
    .replace(SPACED_WIN_PATH_RE, (m) => basenameOfPath(m))
    .replace(LONG_NUMBER_RE, "the number shown in chat")
    .replace(/[*_`~#>|]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

/**
 * Sanitizes tool activity badge labels so even legacy saved threads never display
 * raw shell flags, JSON snippets, or full user home directory paths in the UI.
 */
export function formatSafeToolBadgeLabel(rawLabel?: string | null): string {
  if (!rawLabel) return "Running step...";
  if (rawLabel.includes("{") && rawLabel.includes('":')) {
    return "Completed tool step";
  }
  const cleaned = rawLabel
    .replace(FULL_UNIX_PATH_RE, (m) => basenameOfPath(m))
    .replace(FULL_WIN_PATH_RE, (m) => basenameOfPath(m))
    .replace(/\s+/g, " ")
    .trim();
  return cleaned.length > 76 ? `${cleaned.slice(0, 75).trimEnd()}…` : cleaned;
}
