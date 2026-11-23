"""Phrasing from the token text (the ambient style; the readout ignores it).

Each token gets
- a pause: what its trailing punctuation does to the clock.
    "stop"       . ! ? (and ." ?" etc.): a cadence, then a rest
    "paragraph"  a blank line: a rest
    "breath"     , ; : or a newline: a shorter rest
- a weight: how its melody note sounds.
    "word"   a held note (content words, numbers, a stop's cadence note)
    "light"  a short, quiet note (function words, the rest of a split word,
             symbols): it doesn't cut off the word note under it
    "none"   no note (spaces, indents, a breath's bare punctuation)

Both depend only on the token's own text and the one before, so live mode
(which has no lookahead) and offline renders agree.
"""
from __future__ import annotations

import re

_STOP = re.compile(r"(\.\.\.|[.!?…。！？])[\"'”’)\]*]*\s*$")
_BREATH = re.compile(r"[,;:，；：][\"'”’)\]*]*\s*$")

FUNCTION_WORDS = frozenset("""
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
""".split())


def pause(text: str) -> str | None:
    if not text.strip():
        return "paragraph" if "\n\n" in text else ("breath" if "\n" in text else None)
    if _STOP.search(text):
        return "stop"
    if "\n\n" in text:
        return "paragraph"
    if "\n" in text or _BREATH.search(text):
        return "breath"
    return None


def weight(text: str, prev_text: str | None, p: str | None = None) -> str:
    p = pause(text) if p is None else p
    if not any(ch.isalnum() for ch in text):
        if p == "stop":
            return "word"            # the cadence note
        if p is not None or not text.strip():
            return "none"
        return "light"               # a bare symbol: - ( ** ``` #
    start = text[:1]
    if prev_text and (start.isalnum() or start == "'") and prev_text[-1:].isalnum():
        return "light"               # the rest of a split word: 'od' 'ora', "'s"
    word = re.sub(r"[^\w']", "", text.strip().lower())
    return "light" if word in FUNCTION_WORDS else "word"


def rest_tokens(text: str, playback: dict) -> float:
    """Extra silence after this token, in token lengths ([playback].rest_*)."""
    p = pause(text)
    return float(playback.get(f"rest_{p}", 0.0)) if p else 0.0
