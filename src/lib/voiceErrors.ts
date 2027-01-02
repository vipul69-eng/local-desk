/**
 * Turns raw voice errors (the OS speech APIs' localized descriptions, Whisper and download
 * errors, WebView speech error codes) into a fixed set of plain sentences. Raw text is never
 * shown to the user.
 */
const RULES: Array<[RegExp, string]> = [
  [
    /permission|not authori[sz]ed|denied|not-allowed|privacy/i,
    "Local Desk doesn't have permission to use the microphone or speech recognition. Turn it on in System Settings, then try again.",
  ],
  [/no space|disk (?:is )?full|not enough (?:free )?(?:disk )?space/i, "There isn't enough free disk space for the speech model."],
  [
    /download|network|internet|offline|timed? ?out|checksum|hash|sha-?256/i,
    "The speech model couldn't be downloaded. Check your internet connection and try again.",
  ],
  [/not supported|unsupported|unavailable on this/i, "Voice input isn't available on this computer."],
  [/no-speech|no speech|nothing (?:was )?heard/i, "I didn't hear anything. Try again."],
  [
    /audio-capture|microphone|input device|audio (?:engine|session|unit)|avaudio/i,
    "The microphone couldn't be started. Check that one is connected and not in use by another app.",
  ],
];

const FALLBACK = "Voice stopped working. Turn voice off and on again to retry.";

export function friendlyVoiceError(raw: string): string {
  for (const [pattern, message] of RULES) {
    if (pattern.test(raw)) return message;
  }
  return FALLBACK;
}
