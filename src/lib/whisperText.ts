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

  if (ALWAYS_INVENTED.some((phrase) => plain === phrase || plain.startsWith(`${phrase} `))) {
    return true;
  }
  if (voicedMs > 0 && voicedMs < SHORT_SOUND_MS && INVENTED_WHEN_SHORT.has(plain)) {
    return true;
  }
  return isRepetitionLoop(plain.split(" "));
}

/**
 * What the user said, or "" if the transcript holds no real speech.
 * Pass `voicedMs` as 0 when it is unknown; duration-based checks are then skipped.
 */
export function normalizeWhisperTranscript(raw: string, voicedMs: number): string {
  const spoken = stripNonSpeech(raw);
  if (!spoken || isLikelyInvented(spoken, voicedMs)) return "";
  return spoken;
}
