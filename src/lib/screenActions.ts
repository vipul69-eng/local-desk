/**
 * Pure logic for "talk to what's on my screen": understanding a spoken or typed command
 * ("show me Export", "click Save", "click it") and finding the on-screen element it refers to.
 *
 * Nothing in this file touches the screen. It only decides what the user asked for and which
 * detected element matches, so it can be unit-tested without the app running.
 *
 * Safety rule encoded here: a click intent is only ever produced from the user's own words.
 * Assistant replies can cause a highlight (see `extractQuotedLabels`) but never a click.
 */
import type { LogicalRect, MonitorLogicalBounds, UiElement } from "../types";

// ---------------- INTENT PARSING ----------------

export type ScreenIntent =
  /** "show me the Export button", "where is Settings" — highlight only, never click. */
  | { kind: "show"; target: string; roleHint: string | null }
  /** "click Export", "open the File menu" — press the named element. */
  | {
      kind: "click";
      target: string;
      roleHint: string | null;
      /**
       * Softer verbs ("open", "select", "go to") are common in ordinary conversation, so they
       * never press anything outright: a near-exact match is highlighted and offered instead.
       */
      soft: boolean;
      /** The user literally said "click", so "I couldn't find it" is a fair direct answer. */
      saidClick: boolean;
    }
  /**
   * "click it" (explicit) or "yes" (not explicit) after something was highlighted.
   * `saidClick`: the verb was click / press / tap, as opposed to "open it" or "select that".
   */
  | { kind: "click-pending"; explicit: boolean; saidClick: boolean }
  /** "the other one" / "not that one" — move the highlight to the next match. */
  | { kind: "next-match" }
  /** "hide the highlight" (explicit) or "no" / "never mind" right after being asked. */
  | { kind: "dismiss"; explicit: boolean };

const LEADING_FILLERS = [
  "hey local desk",
  "okay local desk",
  "ok local desk",
  "local desk",
  "hey assistant",
  "assistant",
  "please go ahead and",
  "go ahead and",
  "can you please",
  "could you please",
  "would you please",
  "will you please",
  "can you just",
  "could you just",
  "can you",
  "could you",
  "would you",
  "will you",
  "can u",
  "i want you to",
  "i need you to",
  "i would like you to",
  "i'd like you to",
  "i want to",
  "i need to",
  "i would like to",
  "i'd like to",
  "i wanna",
  "let's",
  "lets",
  "let us",
  "all right",
  "alright",
  "okay",
  "ok",
  "hey",
  "so",
  "now",
  "then",
  "and",
  "um",
  "uh",
  "well",
  "also",
  "please",
  "just",
  "quickly",
  "kindly",
  "yes",
  "yeah",
  "yep",
  "sure",
  "great",
  "cool",
  "perfect",
  "thanks",
  "thank you",
].sort((a, b) => b.length - a.length);

const TRAILING_FILLERS = [
  " right now",
  " for me",
  " please",
  " now",
  " thanks",
  " thank you",
  " on the screen",
  " on my screen",
  " on this screen",
  " on screen",
  " on the page",
  " on this page",
  " on my page",
  " on the website",
  " on this website",
  " on the site",
  " on this site",
  " in the window",
  " in this window",
].sort((a, b) => b.length - a.length);

const AFFIRMATIVES = new Set([
  "yes",
  "yeah",
  "yep",
  "yup",
  "yes please",
  "please do",
  "go ahead",
  "go for it",
  "yes go ahead",
  "yes do it",
  "do it",
  "do that",
  "sure go ahead",
  "that one",
  "yes that one",
]);

const SOFT_DISMISSALS = new Set([
  "no",
  "nope",
  "nah",
  "no thanks",
  "no thank you",
  "don't",
  "do not",
  "don't click",
  "don't click it",
  "don't click that",
  "do not click",
  "do not click it",
  "do not click that",
  "never mind",
  "nevermind",
  "cancel",
  "cancel that",
  "leave it",
]);

const NEXT_MATCH_PHRASES = new Set([
  "the other one",
  "other one",
  "the next one",
  "next one",
  "next",
  "another one",
  "not that one",
  "not this one",
  "not that",
  "wrong one",
  "the wrong one",
  "that's the wrong one",
  "show me the next one",
  "show me the other one",
  "show the next one",
  "show the other one",
]);

/** "press enter" means the key, not a control labelled Enter. Keys are not handled here. */
const KEY_NAMES = new Set([
  "enter",
  "return",
  "escape",
  "esc",
  "tab",
  "space",
  "spacebar",
  "space bar",
  "delete",
  "backspace",
  "up",
  "down",
  "left",
  "right",
  "shift",
  "control",
  "ctrl",
  "command",
  "cmd",
  "option",
  "alt",
  "home",
  "end",
  "page up",
  "page down",
]);

/** First words that mean "show me …" is a request for information, not for a screen element. */
const NON_ELEMENT_STARTS = new Set([
  "how",
  "what",
  "why",
  "when",
  "where",
  "who",
  "whom",
  "whose",
  "which",
  "a",
  "an",
  "some",
  "any",
  "more",
  "all",
  "everything",
  "anything",
  "something",
  "your",
  "yourself",
  "me",
  "us",
  "example",
  "examples",
  "steps",
  "if",
  "whether",
  "it",
  "them",
]);

const CONFIDENT_CLICK_VERBS = new Set(["click", "press", "tap"]);

const ROLE_NOUN_PATTERN =
  "button|btn|hyperlink|link|tab|menu item|menu option|menu|option|icon|text field|input field|field|input|text box|textbox|search box|box|checkbox|check box|drop-down|drop down|dropdown|radio button|item|toggle|switch|thing|control|section";

const TRAILING_ROLE_NOUN = new RegExp(`^(.+?) (${ROLE_NOUN_PATTERN})$`);

const LABELLED_AS = new RegExp(
  `^(?:(?:the|a|an|that|this|my) )?(?:(${ROLE_NOUN_PATTERN}|one|label|text) )?` +
    `(?:that says|which says|that reads|saying|labeled|labelled|called|named|titled|marked|` +
    `with the text|with the label|with the name|with text|with label) (.+)$`
);

function roleFromNoun(noun: string | undefined | null): string | null {
  switch ((noun ?? "").trim()) {
    case "button":
    case "btn":
      return "button";
    case "link":
    case "hyperlink":
      return "link";
    case "tab":
      return "tab";
    case "menu":
    case "menu item":
    case "menu option":
    case "option":
      return "menu_item";
    case "field":
    case "text field":
    case "input field":
    case "input":
    case "text box":
    case "textbox":
    case "search box":
    case "box":
      return "input";
    case "checkbox":
    case "check box":
    case "toggle":
    case "switch":
      return "checkbox";
    case "dropdown":
    case "drop down":
    case "drop-down":
      return "dropdown";
    case "radio button":
      return "radio";
    default:
      return null;
  }
}

/** Lowercases, removes punctuation that speech-to-text adds, and collapses whitespace. */
export function normalizeUtterance(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201c\u201d"]/g, " ")
    .replace(/[,;:!?]/g, " ")
    .replace(/[.\u2026]+(?=\s|$)/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function stripLeadingFillers(input: string): string {
  let s = input;
  let changed = true;
  while (changed) {
    changed = false;
    for (const filler of LEADING_FILLERS) {
      if (s.length > filler.length && s.startsWith(`${filler} `)) {
        s = s.slice(filler.length + 1).trim();
        changed = true;
        break;
      }
    }
  }
  return s;
}

function stripTrailingFillers(input: string): string {
  let s = input;
  let changed = true;
  while (changed) {
    changed = false;
    for (const filler of TRAILING_FILLERS) {
      if (s.length > filler.length && s.endsWith(filler)) {
        s = s.slice(0, s.length - filler.length).trim();
        changed = true;
        break;
      }
    }
  }
  return s;
}

interface CleanTarget {
  label: string;
  roleHint: string | null;
}

/** Turns "the big Export button" into `{ label: "big export", roleHint: "button" }`. */
function cleanTarget(rest: string): CleanTarget | null {
  let t = rest.trim();
  let roleHint: string | null = null;

  const labelled = t.match(LABELLED_AS);
  if (labelled) {
    roleHint = roleFromNoun(labelled[1]);
    t = labelled[2].trim();
  }

  const stripLeadingWords = (value: string): string => {
    let v = value;
    let again = true;
    while (again) {
      const next = v.replace(/^(?:on|onto|to|at|in|into|the|a|an|my|that|this|those|these) /, "");
      again = next !== v;
      v = next;
    }
    return v;
  };

  t = stripLeadingWords(t);
  t = t.replace(/ (?:is|are)(?: located| at)?$/, "").trim();

  const roleTail = t.match(TRAILING_ROLE_NOUN);
  if (roleTail && roleTail[1].trim().length > 0) {
    roleHint = roleHint ?? roleFromNoun(roleTail[2]);
    t = stripLeadingWords(roleTail[1].trim());
  }

  t = t.trim();
  if (!/[\p{L}\p{N}]/u.test(t)) return null;
  return { label: t, roleHint };
}

const CLICK_WITH_TARGET =
  /^(click|press|tap|hit|push|select|choose|pick|open|activate|toggle|check|uncheck|tick|untick|go to|switch to|jump to|navigate to|take me to)(?: (?:on|onto|in|into|to))? (.+)$/;

const CLICK_PENDING =
  /^(click|press|tap|hit|push|select|choose|open|activate)(?: on)? (?:it|that|this|there|that one|this one|the highlighted one|the highlighted (?:button|link|tab|item|option|field)|the one you (?:showed|highlighted|found))$/;

const EXPLICIT_DISMISS =
  /^(?:hide|clear|remove|dismiss|close|turn off|get rid of) (?:the |that |this )?(?:highlight|highlighting|overlay|box|ring|marker|pointer|outline)$/;

const SHOW_PATTERNS: RegExp[] = [
  /^(?:show me |show |tell me |do you know )?where (?:is|are|can i find|do i find|would i find|i can find|to find) (.+)$/,
  /^where's (.+)$/,
  /^(?:show me |show |tell me )?where (.+?) (?:is|are)(?: located| at)?$/,
  /^(?:show me|show|point me to|point to|point at|point out|highlight|find me|find|locate|help me find|help me locate|i can't find|i cannot find|i can not find|i cant find|i don't see|i do not see|i'm looking for|i am looking for|im looking for|looking for) (.+)$/,
  /^which (?:one )?is (.+)$/,
];

const MAX_TARGET_WORDS = 7;

/**
 * Decides whether an utterance is a screen command. Returns `null` for everything else,
 * which then goes to the assistant as an ordinary message.
 */
export function parseScreenIntent(raw: string): ScreenIntent | null {
  const base = normalizeUtterance(raw);
  if (!base) return null;

  // Modified clicks (right-click, double-click, ⌘-click) are not supported; let the assistant answer.
  if (/\b(?:right|double|triple|control|ctrl|command|cmd|shift|option|alt)[ -]click/.test(base)) {
    return null;
  }

  const s = stripTrailingFillers(stripLeadingFillers(base));
  if (!s) return null;

  if (EXPLICIT_DISMISS.test(s) || /^stop (?:highlighting|showing(?: it| that)?|pointing)$/.test(s)) {
    return { kind: "dismiss", explicit: true };
  }
  if (SOFT_DISMISSALS.has(base) || SOFT_DISMISSALS.has(s)) {
    return { kind: "dismiss", explicit: false };
  }
  if (NEXT_MATCH_PHRASES.has(base) || NEXT_MATCH_PHRASES.has(s)) {
    return { kind: "next-match" };
  }

  if (s === "click") {
    return { kind: "click-pending", explicit: true, saidClick: true };
  }
  const pendingClick = s.match(CLICK_PENDING);
  if (pendingClick) {
    return {
      kind: "click-pending",
      explicit: true,
      saidClick: CONFIDENT_CLICK_VERBS.has(pendingClick[1]),
    };
  }
  if (AFFIRMATIVES.has(base) || AFFIRMATIVES.has(s)) {
    return { kind: "click-pending", explicit: false, saidClick: false };
  }

  const click = s.match(CLICK_WITH_TARGET);
  if (click) {
    const verb = click[1];
    const target = cleanTarget(click[2]);
    if (!target) return null;
    if (target.label.split(" ").length > MAX_TARGET_WORDS) return null;
    if (
      (verb === "press" || verb === "hit" || verb === "push" || verb === "tap") &&
      target.roleHint === null &&
      KEY_NAMES.has(target.label)
    ) {
      return null;
    }
    return {
      kind: "click",
      target: target.label,
      roleHint: target.roleHint,
      soft: !CONFIDENT_CLICK_VERBS.has(verb),
      saidClick: verb === "click",
    };
  }

  for (const pattern of SHOW_PATTERNS) {
    const m = s.match(pattern);
    if (!m) continue;
    // "show me how to…", "show me a summary…" are questions for the assistant, not element names.
    if (NON_ELEMENT_STARTS.has(m[1].split(" ")[0])) return null;
    const target = cleanTarget(m[1]);
    if (!target) return null;
    const words = target.label.split(" ");
    if (words.length > MAX_TARGET_WORDS) return null;
    if (NON_ELEMENT_STARTS.has(words[0])) return null;
    return { kind: "show", target: target.label, roleHint: target.roleHint };
  }

  return null;
}

// ---------------- LABEL MATCHING ----------------

/** Minimum score to highlight something as "this is probably what you mean". */
export const SHOW_MIN_SCORE = 0.72;
/** Minimum score to click on "click / press / tap <label>". */
export const CLICK_MIN_SCORE = 0.8;
/** Minimum score to act at all on softer verbs such as "open" or "select". */
export const CLICK_SOFT_MIN_SCORE = 0.9;
/** Minimum score for the assistant's own reply to trigger a highlight. */
export const GUIDE_MIN_SCORE = 0.9;
/** Matches within this distance of the best one count as "also could be it". */
export const AMBIGUITY_MARGIN = 0.04;

export function tokenizeLabel(text: string): string[] {
  return text
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/&/g, " and ")
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

function withinOneEdit(a: string, b: string): boolean {
  if (a === b) return true;
  const la = a.length;
  const lb = b.length;
  if (Math.abs(la - lb) > 1) return false;
  let i = 0;
  let j = 0;
  let edits = 0;
  while (i < la && j < lb) {
    if (a[i] === b[j]) {
      i++;
      j++;
      continue;
    }
    edits++;
    if (edits > 1) return false;
    if (la > lb) i++;
    else if (lb > la) j++;
    else {
      i++;
      j++;
    }
  }
  if (i < la || j < lb) edits++;
  return edits <= 1;
}

/**
 * How alike two words are: 1 identical, 0.95 singular/plural, 0.9 one typo apart,
 * 0.7 one is merely the start of the other (too weak to click on), 0 otherwise.
 */
function tokenSimilarity(a: string, b: string): number {
  if (a === b) return 1;
  if (a === `${b}s` || b === `${a}s` || a === `${b}es` || b === `${a}es`) return 0.95;
  const minLen = Math.min(a.length, b.length);
  if (minLen >= 5 && withinOneEdit(a, b)) return 0.9;
  if (minLen >= 4 && (a.startsWith(b) || b.startsWith(a))) return 0.7;
  return 0;
}

const STRONG_TOKEN = 0.9;
const WEAK_TOKEN = 0.7;
/** Ceiling for any match that relied on a word-prefix guess: enough to show, never to click. */
const WEAK_MATCH_CAP = 0.78;

export interface LabelScore {
  score: number;
  /** For "query is part of the label" matches: which label words matched. */
  span: { start: number; count: number } | null;
}

function findContiguous(needle: string[], haystack: string[]): number {
  if (needle.length === 0 || needle.length > haystack.length) return -1;
  for (let i = 0; i + needle.length <= haystack.length; i++) {
    let ok = true;
    for (let j = 0; j < needle.length; j++) {
      if (tokenSimilarity(needle[j], haystack[i + j]) < STRONG_TOKEN) {
        ok = false;
        break;
      }
    }
    if (ok) return i;
  }
  return -1;
}

function isOrderedSubsequence(needle: string[], haystack: string[]): boolean {
  let j = 0;
  for (let i = 0; i < haystack.length && j < needle.length; i++) {
    if (tokenSimilarity(needle[j], haystack[i]) >= STRONG_TOKEN) j++;
  }
  return j === needle.length;
}

/** Scores how well a spoken label (`query`) names an on-screen label. Both are word lists. */
export function scoreLabelMatch(query: string[], label: string[]): LabelScore {
  const none: LabelScore = { score: 0, span: null };
  if (query.length === 0 || label.length === 0) return none;

  if (query.join(" ") === label.join(" ")) return { score: 1, span: null };
  if (query.join("") === label.join("")) return { score: 0.97, span: null };

  // One- and two-letter requests ("ok", "x") must match exactly or not at all.
  if (query.length === 1 && query[0].length <= 2) return none;

  if (query.length === label.length) {
    const sims = query.map((tok, i) => tokenSimilarity(tok, label[i]));
    if (sims.every((v) => v >= WEAK_TOKEN)) {
      const avg = sims.reduce((sum, v) => sum + v, 0) / sims.length;
      const raw = 0.8 + 0.16 * avg;
      const hasWeak = sims.some((v) => v < STRONG_TOKEN);
      return { score: hasWeak ? Math.min(raw, WEAK_MATCH_CAP) : raw, span: null };
    }
  }

  // The label says more than the user did: "export" → "Export as PDF".
  const inLabel = findContiguous(query, label);
  if (inLabel >= 0) {
    const score = 0.76 + 0.2 * (query.length / label.length) + (inLabel === 0 ? 0.02 : 0);
    return { score: Math.min(score, 0.98), span: { start: inLabel, count: query.length } };
  }

  // The user said more than the label does: "big blue sign in" → "Sign in". Some of their words
  // are unaccounted for, so this is good enough to point at but not to click without asking.
  if (label.join("").length >= 3 && findContiguous(label, query) >= 0) {
    return { score: Math.min(0.79, 0.68 + 0.2 * (label.length / query.length)), span: null };
  }

  // Same words in order with gaps: "export pdf" → "Export as PDF".
  if (query.length >= 2 && isOrderedSubsequence(query, label)) {
    return { score: 0.72 + 0.2 * (query.length / label.length), span: null };
  }

  // Otherwise count shared words regardless of order. Never strong enough to click on.
  let matchedQuery = 0;
  let allStrong = true;
  const labelHit = new Array<boolean>(label.length).fill(false);
  for (const q of query) {
    let best = 0;
    let bestIdx = -1;
    for (let i = 0; i < label.length; i++) {
      const sim = tokenSimilarity(q, label[i]);
      if (sim > best) {
        best = sim;
        bestIdx = i;
      }
    }
    if (best >= WEAK_TOKEN && bestIdx >= 0) {
      matchedQuery++;
      labelHit[bestIdx] = true;
      if (best < STRONG_TOKEN) allStrong = false;
    }
  }
  const precision = matchedQuery / query.length;
  if (precision < 0.5) return none;
  const recall = labelHit.filter(Boolean).length / label.length;
  if (precision === 1 && recall === 1 && allStrong) return { score: 0.88, span: null };
  const blended = 0.6 * precision + 0.4 * recall;
  return { score: Math.min(WEAK_MATCH_CAP, 0.3 + 0.5 * blended), span: null };
}

export interface ElementMatch {
  element: UiElement;
  /** 0..1 confidence that this element is what the user named. */
  score: number;
  /** `score` plus a small bonus when the element kind matches ("the Export *button*"). */
  rank: number;
  /** Where to highlight / click: the element, or just the matched words inside a long text line. */
  rect: LogicalRect;
}

/**
 * For a match inside a long line of recognised text ("File Edit View Export Help"), narrows the
 * rectangle to roughly where the matched words sit, so a click lands on them and not mid-line.
 */
function narrowRectToSpan(
  element: UiElement,
  labelTokens: string[],
  span: { start: number; count: number } | null
): LogicalRect {
  const full = element.bounds;
  if (!span || element.source !== "ocr" || labelTokens.length < 3) return full;
  if (full.height <= 0 || full.width / full.height < 4) return full;

  const lengths = labelTokens.map((t) => t.length + 1);
  const total = lengths.reduce((sum, n) => sum + n, 0);
  if (total <= 0) return full;
  const before = lengths.slice(0, span.start).reduce((sum, n) => sum + n, 0);
  const inside = lengths.slice(span.start, span.start + span.count).reduce((sum, n) => sum + n, 0);

  const x = full.x + (before / total) * full.width;
  const width = Math.max(12, (inside / total) * full.width);
  return { x, y: full.y, width: Math.min(width, full.x + full.width - x), height: full.height };
}

/** Ranks detected elements against a spoken label, best first. Weak matches are dropped. */
export function rankElements(
  elements: UiElement[],
  targetLabel: string,
  roleHint: string | null
): ElementMatch[] {
  const queryTokens = tokenizeLabel(targetLabel);
  if (queryTokens.length === 0) return [];

  const matches: ElementMatch[] = [];
  for (const element of elements) {
    const labelTokens = tokenizeLabel(element.label);
    const { score, span } = scoreLabelMatch(queryTokens, labelTokens);
    if (score < 0.5) continue;

    let roleBonus = 0;
    if (roleHint) {
      const role = element.role === "password_input" ? "input" : element.role;
      if (role === roleHint) roleBonus = 0.03;
    }
    matches.push({
      element,
      score,
      rank: score + roleBonus,
      rect: narrowRectToSpan(element, labelTokens, span),
    });
  }

  matches.sort((a, b) => {
    if (b.rank !== a.rank) return b.rank - a.rank;
    if (a.element.source !== b.element.source) return a.element.source === "ax" ? -1 : 1;
    return a.element.id - b.element.id;
  });
  return matches;
}

/** The best match plus any others that are about as good (same label elsewhere on screen). */
export function topCandidates(matches: ElementMatch[], minScore: number): ElementMatch[] {
  const best = matches[0];
  if (!best || best.score < minScore) return [];
  return matches.filter((m) => m.score >= minScore && m.rank >= best.rank - AMBIGUITY_MARGIN);
}

// ---------------- WORDING HELPERS ----------------

/** "at the top right", "in the middle" — where a rectangle sits on its monitor, for speech. */
export function describePosition(rect: LogicalRect, monitor: MonitorLogicalBounds): string {
  const w = Math.max(1, monitor.width);
  const h = Math.max(1, monitor.height);
  const cx = (rect.x + rect.width / 2 - monitor.x) / w;
  const cy = (rect.y + rect.height / 2 - monitor.y) / h;
  const col = cx < 0.34 ? "left" : cx > 0.66 ? "right" : "center";
  const row = cy < 0.34 ? "top" : cy > 0.66 ? "bottom" : "middle";

  if (row === "middle") {
    if (col === "left") return "on the left side";
    if (col === "right") return "on the right side";
    return "in the middle";
  }
  if (col === "center") return `at the ${row}`;
  return `at the ${row} ${col}`;
}

/** Shortens a detected label so it reads well in a sentence and in the on-screen tooltip. */
export function displayLabel(label: string, maxChars = 42): string {
  const clean = label.replace(/\s+/g, " ").trim();
  if (clean.length <= maxChars) return clean;
  return `${clean.slice(0, maxChars - 1).trimEnd()}…`;
}

/**
 * Pulls out the control names an assistant reply mentions — text in "quotes", **bold** or
 * `code` — so the first one that exists on screen can be highlighted as the next step.
 */
export function extractQuotedLabels(text: string, maxLabels = 6): string[] {
  const found: string[] = [];
  const seen = new Set<string>();
  const pattern =
    /"([^"\n]{1,48})"|\u201c([^\u201d\n]{1,48})\u201d|\*\*([^*\n]{1,48})\*\*|`([^`\n]{1,48})`/g;

  let m: RegExpExecArray | null;
  while ((m = pattern.exec(text)) !== null && found.length < maxLabels) {
    const rawLabel = (m[1] ?? m[2] ?? m[3] ?? m[4] ?? "").trim().replace(/[.,:;!?]+$/, "");
    const tokens = tokenizeLabel(rawLabel);
    if (tokens.length === 0 || tokens.length > 5) continue;
    const key = tokens.join(" ");
    if (seen.has(key)) continue;
    seen.add(key);
    found.push(rawLabel);
  }
  return found;
}

function centerOf(rect: LogicalRect): { x: number; y: number } {
  return { x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 };
}

/** Distance in screen points between the centres of two rectangles. */
export function centerDistance(a: LogicalRect, b: LogicalRect): number {
  const ca = centerOf(a);
  const cb = centerOf(b);
  return Math.hypot(ca.x - cb.x, ca.y - cb.y);
}

/**
 * Could this "command" be the microphone picking up the app's own voice?
 *
 * True when every word of the utterance appears, in order and close together, in what the app
 * was just saying aloud. Used as a last line of defence so a leaked echo of an assistant reply
 * such as `Click "Export"` can never turn into a real click.
 */
export function isLikelyEchoOf(utterance: string, spokenText: string): boolean {
  const said = tokenizeLabel(utterance);
  const spoken = tokenizeLabel(spokenText);
  if (said.length === 0 || spoken.length === 0 || said.length > spoken.length) return false;

  // Speech recognition may drop a word or two of an echo, so allow small gaps.
  const maxSpan = said.length + 2;
  for (let start = 0; start < spoken.length; start++) {
    if (tokenSimilarity(said[0], spoken[start]) < WEAK_TOKEN) continue;
    let matched = 1;
    const end = Math.min(spoken.length, start + maxSpan);
    for (let i = start + 1; i < end && matched < said.length; i++) {
      if (tokenSimilarity(said[matched], spoken[i]) >= WEAK_TOKEN) matched++;
    }
    if (matched === said.length) return true;
  }
  return false;
}

// ---------------- SPOKEN REPLIES ----------------

function q(label: string): string {
  return `"${displayLabel(label)}"`;
}

/**
 * Everything the app says back about a screen command.
 *
 * These lines are read aloud, so none of them may contain words that would themselves be a
 * command if the microphone picked them up ("click it", "yes", "the other one", "press <label>").
 * That is why they name the element first and use passive wording. The phrases the user can say
 * are shown in the on-screen tooltip instead (`screenHints`), which is never spoken.
 */
export const screenReplies = {
  highlighted: (label: string, where: string) =>
    `${q(label)} is highlighted ${where}. Tell me if you want it pressed.`,
  highlightedOneOfMany: (count: number, spoken: string, where: string) =>
    `I found ${count} places that say ${q(spoken)} and highlighted the first, ${where}. ` +
    `Tell me if you want a different match, or want it pressed.`,
  closestMatch: (label: string, where: string) =>
    `The closest match is ${q(label)}, highlighted ${where}. Tell me if you want it pressed.`,
  unsureMatch: (label: string, where: string) =>
    `I'm not sure I found it. The closest is ${q(label)}, highlighted ${where}. ` +
    `Tell me if that's the right spot.`,
  ambiguousClick: (count: number, spoken: string, where: string) =>
    `I see ${count} places that say ${q(spoken)} and highlighted the first, ${where}. ` +
    `Tell me if that's the right spot.`,
  clicked: (label: string) => `Done, ${q(label)} is clicked.`,
  pressedUnconfirmed: (label: string) =>
    `${q(label)} was pressed and the app is still responding.`,
  nextMatch: (where: string) =>
    `Moved to another match, ${where}. Tell me if you want it pressed.`,
  onlyMatch: (label: string) => `${q(label)} is the only match I can see.`,
  nothingHighlighted: () =>
    `Nothing is highlighted yet. Name the button you want and I'll find it.`,
  notFound: (spoken: string) =>
    `I couldn't find ${q(spoken)} on your screen, so nothing was pressed. ` +
    `Try the exact words on the button.`,
  screenUnreadable: () => `I couldn't read the screen just now, so nothing was pressed.`,
  vanished: (label: string) =>
    `I can't see ${q(label)} where it was any more, so nothing was pressed. ` +
    `Ask me to find it again if you still want it.`,
  possibleEcho: () =>
    `I may have just heard my own voice, so nothing was pressed. If that was you, say it once more.`,
  busy: () => `One moment, I'm still working on the previous request.`,
  cleared: () => `Okay, the highlight is gone.`,
  leftAlone: () => `Okay, leaving that alone.`,
  unknownApp: (label: string) =>
    `I couldn't tell which app ${q(label)} belongs to, so it's only highlighted.`,
  needsSeeScreen: () => `Turn on See Screen and I can find things on your screen for you.`,
  failure: (reason: string | undefined, label: string) => {
    switch (reason) {
      case "accessibility_permission":
        return (
          `I need Accessibility permission before anything can be pressed. Allow Local Desk in System ` +
          `Settings, under Privacy and Security, Accessibility, then ask again.`
        );
      case "covered_by_local_desk":
        return `This window is covering ${q(label)}. Move it aside and ask again.`;
      case "covered_by_other_window":
        return `${q(label)} is in a window that isn't in front. Bring that window forward and ask again.`;
      case "disabled":
        return `${q(label)} is disabled right now, so it can't be pressed.`;
      case "unsupported_platform":
        return `Pressing things for you isn't available on this system yet, but ${q(label)} is highlighted.`;
      default:
        return `${q(label)} could not be pressed. It's still highlighted for you.`;
    }
  },
};

/** Short on-screen tooltip text next to the highlight. Shown, never spoken. */
export const screenHints = {
  offerClick: `Say "click it"`,
  offerClickOrNext: `Say "click it" or "the other one"`,
  confirmSpot: `Is this it? Say "click it"`,
  nextStep: "Next step",
  clicking: "Clicking",
  clicked: "Clicked",
  failed: "Couldn't click",
  here: "Here",
};
