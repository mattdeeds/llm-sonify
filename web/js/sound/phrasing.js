// Phrasing from the token text: a port of sonify/phrasing.py (the ambient
// style's pauses and note weights; the readout ignores them).

const STOP = /(\.\.\.|[.!?…。！？])["'”’)\]*]*\s*$/u;
const BREATH = /[,;:，；：]["'”’)\]*]*\s*$/u;
const ALNUM = /[\p{L}\p{N}]/u;
const NOT_WORD = /[^\p{L}\p{N}_']/gu;

const FUNCTION_WORDS = new Set(`
a an the of to in on at by for with from as into onto than then
is are was were be been being am do does did has have had will would can could
shall should may might must
and or but nor so if not no yes
it its this that these those there here
i me my you your he him his she her we us our they them their
what which who whom whose where when how why
very just also too
le la les l un une des de du d et ou est sont au aux en à ce cet cette ces
que qui ne pas se sa son ses nous vous il elle ils elles je tu on y
`.split(/\s+/).filter(Boolean));

const isAlnum = (ch) => ch !== undefined && ALNUM.test(ch);

export function pause(text) {
  if (!text.trim()) return text.includes("\n\n") ? "paragraph" : text.includes("\n") ? "breath" : null;
  if (STOP.test(text)) return "stop";
  if (text.includes("\n\n")) return "paragraph";
  if (text.includes("\n") || BREATH.test(text)) return "breath";
  return null;
}

export function weight(text, prevText, p = null) {
  p = p === null ? pause(text) : p;
  if (![...text].some(isAlnum)) {
    if (p === "stop") return "word"; // the cadence note
    if (p !== null || !text.trim()) return "none";
    return "light"; // a bare symbol
  }
  const start = [...text][0];
  const prevLast = prevText ? [...prevText].at(-1) : undefined;
  if (prevText && (isAlnum(start) || start === "'") && isAlnum(prevLast)) return "light"; // the rest of a split word
  const word = text.trim().toLowerCase().replace(NOT_WORD, "");
  return FUNCTION_WORDS.has(word) ? "light" : "word";
}

// Extra silence after this token, in token lengths ([playback].rest_*).
export function restTokens(text, playback) {
  const p = pause(text);
  return p ? (playback[`rest_${p}`] ?? 0.0) : 0.0;
}
