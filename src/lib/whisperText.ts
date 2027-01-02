/**
 * Tidies what the local Whisper model returns before the app treats it as something the user said.
 *
 * Whisper is accurate on speech, but on silence, breathing or background noise it can invent
 * text. The inventions are very recognisable: sound descriptions such as "[BLANK_AUDIO]" or
 * "(music)", and stock phrases from the videos it was trained on ("Thanks for watching!").
 * Without this, a cough could make the assistant answer "You're welcome".
 *
 * Pure functions, no browser or Tauri APIs, so they can be tested with `node --test`.
 */

/** Below this much actual sound, a lone filler word is taken to be noise, not speech. */
const SHORT_SOUND_MS = 600;

/** Never something a person says to an assistant; always an invention. */
const ALWAYS_INVENTED = [
  "thanks for watching",
  "thank you for watching",
  "thank you so much for watching",
  "thanks for listening",
  "thank you for listening",
  "please subscribe",
  "like and subscribe",
  "dont forget to subscribe",
  "subscribe to my channel",
  "subscribe to the channel",
  "see you in the next video",
  "ill see you in the next video",
  "see you next time",
];

/** Caption credits: invented when the whole short transcript starts with one ("subtitles by X"). */
const INVENTED_CREDIT_PREFIXES = [
  "subtitles by the amara org community",
  "subtitles by",
  "transcribed by",
  "transcription by",
  "captions by",
];

/** Plausible speech, but when it comes out of a very short sound it is almost always noise. */
const INVENTED_WHEN_SHORT = new Set([
  "you",
  "thank you",
  "thanks",
  "bye",
  "bye bye",
  "the",
  "i",
  "so",
  "and",
  "uh",
  "um",
  "hmm",
  "mm",
  "oh",
  "ah",
]);

/** Removes sound descriptions and transcript markup, keeping only spoken words. */
export function stripNonSpeech(raw: string): string {
  return raw
    .replace(/\[[^\]]{0,60}\]/g, " ") // [BLANK_AUDIO], [MUSIC], [ Silence ]
    .replace(/\([^)]{0,60}\)/g, " ") // (music), (wind blowing)
    .replace(/\*[^*]{0,60}\*/g, " ") // *laughs*
    .replace(/[♪♫]+/g, " ")
    .replace(/^\s*(?:>>+|-+)\s*/g, "") // speaker-change markers
    .replace(/\s+/g, " ")
    .trim();
}

/** Lowercase words only, for comparing against the phrase lists. */
function comparable(text: string): string {
  return text
    .toLowerCase()
    .replace(/[’']/g, "")
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim();
}

/** The same word or pair of words over and over: a decoding loop, not speech. */
function isRepetitionLoop(words: string[]): boolean {
  if (words.length < 8) return false;
  return new Set(words).size <= 2;
}

/**
 * True when `text` is more likely something Whisper made up than something the user said.
 * `voicedMs` is how much of the recording was actual sound.
 */
export function isLikelyInvented(text: string, voicedMs: number): boolean {
  const plain = comparable(text);
  if (!plain) return true;

  // Only when the stock phrases are all there is: "Thanks for watching, now summarize the
  // video" is a real request and must not be thrown away.
  let rest = ` ${plain} `;
  let before: string;
  do {
    before = rest;
    for (const phrase of ALWAYS_INVENTED) rest = rest.replace(` ${phrase} `, " ");
  } while (rest !== before);
  if (!rest.trim()) return true;
  const words = plain.split(" ");
  if (
    words.length <= 8 &&
    INVENTED_CREDIT_PREFIXES.some((p) => plain === p || plain.startsWith(`${p} `))
  ) {
    return true;
  }
  if (voicedMs > 0 && voicedMs < SHORT_SOUND_MS && INVENTED_WHEN_SHORT.has(plain)) {
    return true;
  }
  return isRepetitionLoop(words);
}

/**
 * File extensions people say out loud when they name a file ("report dot pdf"). Only these are
 * joined, so ordinary sentences that happen to contain the word "dot" stay as they were.
 */
const SPOKEN_FILE_EXTENSIONS = new Set([
  "pdf",
  "doc",
  "docx",
  "txt",
  "md",
  "csv",
  "xls",
  "xlsx",
  "ppt",
  "pptx",
  "png",
  "jpg",
  "jpeg",
  "gif",
  "heic",
  "mp3",
  "mp4",
  "mov",
  "zip",
  "json",
  "html",
  "key",
  "pages",
  "numbers",
]);

/**
 * Words that never end a file name. "Click the dot key" is about a key, not a file called "the.key",
 * and "save it as dot pdf" names a file type, not a file called "as.pdf". Command words and
 * modifier keys are here too: "open dot zip" or "hit command dot key" must not become a request
 * for a file called "open.zip" or "command.key".
 */
const NOT_A_FILE_NAME = new Set([
  // Articles, possessives, pronouns and quantifiers.
  "a",
  "an",
  "the",
  "this",
  "that",
  "these",
  "those",
  "my",
  "your",
  "our",
  "their",
  "his",
  "her",
  "its",
  "it",
  "them",
  "me",
  "any",
  "each",
  "every",
  "all",
  "some",
  "only",
  "just",
  // Conjunctions and prepositions.
  "and",
  "or",
  "of",
  "to",
  "in",
  "into",
  "on",
  "onto",
  "at",
  "for",
  "with",
  "from",
  "by",
  "as",
  "called",
  "named",
  "is",
  "was",
  // Commands that come right before a file type ("open dot zip", "type dot html").
  "open",
  "show",
  "find",
  "save",
  "export",
  "rename",
  "delete",
  "type",
  "press",
  "hit",
  "tap",
  "click",
  "select",
  // Modifier keys ("hit command dot key" is a key press).
  "command",
  "cmd",
  "control",
  "ctrl",
  "option",
  "alt",
  "shift",
  "fn",
]);

/** A spoken extension, possibly followed by sentence punctuation ("pdf." or "PDF?"). */
const EXTENSION_WORD = /^([\p{L}\p{N}]+)([^\p{L}\p{N}]*)$/u;
/** The word before "dot" must end in a letter or digit to be the end of a file name. */
const ENDS_LIKE_A_NAME = /[\p{L}\p{N}]$/u;

/**
 * Turns spoken file names into written ones: "open report dot pdf" becomes "open report.pdf",
 * so the name can be matched against what is on screen. Whisper writes out what it hears, and
 * without this the request would look for a file called "report" and something called "pdf".
 */
export function joinSpokenFileNames(text: string): string {
  const words = text.trim().split(/\s+/).filter(Boolean);
  if (words.length < 3) return text;

  const out: string[] = [];
  let changed = false;
  for (let i = 0; i < words.length; i++) {
    const word = words[i];
    const prev = out[out.length - 1];
    const next = i + 1 < words.length ? words[i + 1] : undefined;
    if (word.toLowerCase() === "dot" && prev !== undefined && next !== undefined) {
      const ext = EXTENSION_WORD.exec(next);
      if (
        ext &&
        SPOKEN_FILE_EXTENSIONS.has(ext[1].toLowerCase()) &&
        ENDS_LIKE_A_NAME.test(prev) &&
        !NOT_A_FILE_NAME.has(prev.toLowerCase())
      ) {
        // Spoken words carry no case; Whisper may write "PDF", but file names use "pdf".
        out[out.length - 1] = `${prev}.${ext[1].toLowerCase()}${ext[2]}`;
        i += 1;
        changed = true;
        continue;
      }
    }
    out.push(word);
  }
  return changed ? out.join(" ") : text;
}

/**
 * What the user said, or "" if the transcript holds no real speech.
 * Pass `voicedMs` as 0 when it is unknown; duration-based checks are then skipped.
 */
export function normalizeWhisperTranscript(raw: string, voicedMs: number): string {
  const spoken = stripNonSpeech(raw);
  if (!spoken || isLikelyInvented(spoken, voicedMs)) return "";
  return joinSpokenFileNames(spoken);
}
