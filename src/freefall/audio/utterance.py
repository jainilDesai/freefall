"""What a push-to-talk recording asks for, before anything is planned.

  heard_speech(pcm, rate)   False for silence: nothing is transcribed (or sent
                            to a cloud speech service) for a recording without
                            a single loud enough moment
  clean_transcript(text)    drops the non-speech tags speech-to-text writes for
                            noise ("[BLANK_AUDIO]", "(coughing)", "[gunshot]", "♪")
  is_stop(text)             True when the whole utterance is a stop word
                            ("stop", "arrête", "توقف" ...): the session stops
                            the running task instead of starting a new one

Stop words are whole utterances only, so "stop the timer" stays a task.
"""

from __future__ import annotations

import re
import unicodedata

from .vad import rms_dbfs

# Quieter than this in every 30 ms window: digital or near silence. Far below
# speech from any microphone (about -40 to -15 dBFS), so a quiet speaker
# still gets through; a noisy room does too and is left to the transcript check.
SILENCE_DBFS = -55.0
_WINDOW_S = 0.03


def heard_speech(pcm: bytes, rate: int) -> bool:
    step = max(2, int(rate * _WINDOW_S) * 2)
    return any(rms_dbfs(pcm[i : i + step]) > SILENCE_DBFS for i in range(0, len(pcm), step))


# [BLANK_AUDIO], [ Silence ], (coughs), (music), *laughs*, ♪ ... ♪
_TAGS = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*|[♪♫]+")


def clean_transcript(text: str) -> str:
    """The spoken words only; "" when the transcript holds nothing but noise tags."""
    words = _TAGS.sub(" ", text or "")
    if not any(unicodedata.category(ch)[0] in "LN" for ch in words):
        return ""
    return " ".join(words.split())


def _norm(text: str) -> str:
    """Lower case, no punctuation except ' and -, no combining marks (Arabic
    short vowels, decomposed accents), single spaces."""
    s = unicodedata.normalize("NFD", text.replace("’", "'").lower())
    s = "".join(
        " " if unicodedata.category(ch)[0] == "P" and ch not in "'-" else ch
        for ch in s
        if unicodedata.category(ch) != "Mn"
    )
    return " ".join(s.split()).strip(" '-")


_STOP_WORDS = {
    # English
    "stop",
    "stop it",
    "stop now",
    "stop that",
    "stop stop",
    "cancel",
    "cancel that",
    "cancel it",
    "abort",
    "halt",
    "never mind",
    "nevermind",
    "freeze",
    # French
    "arrête",
    "arrete",
    "arrêtez",
    "arretez",
    "arrête-toi",
    "arrête toi",
    "arrête ça",
    "stoppe",
    "annule",
    "annuler",
    # Spanish, Portuguese
    "para",
    "pare",
    "detente",
    "alto",
    "cancela",
    "basta",
    "parar",
    # German
    "stopp",
    "abbrechen",
    "aufhören",
    "hör auf",
    # Arabic (with and without the article and hamza forms)
    "توقف",
    "وقف",
    "قف",
    "أوقف",
    "اوقف",
    "كفى",
    "إلغاء",
    "الغاء",
    "ألغ",
    "الغ",
    # Hindi, Chinese, Japanese, Korean, Russian
    "रुको",
    "बंद करो",
    "रुक जाओ",
    "停",
    "停止",
    "停下",
    "别动",
    "取消",
    "止めて",
    "やめて",
    "ストップ",
    "止まれ",
    "멈춰",
    "그만",
    "정지",
    "стоп",
    "остановись",
    "хватит",
    "отмена",
}
_STOP_WORDS = {_norm(w) for w in _STOP_WORDS}
_POLITE = r"hey|ok|okay|please|freefall|s'il te plait|por favor|bitte|من فضلك"
_LEAD = re.compile(rf"^(?:(?:{_POLITE})\s+)+")
_TRAIL = re.compile(rf"(?:\s+(?:{_POLITE}))+$")


# A whole utterance that approves a close or quit prompt. "ok" is left out on
# purpose: people say it to fill a pause.
_YES_WORDS = {
    _norm(w)
    for w in (
        "yes", "yeah", "yep", "yup", "yes do it", "yes close it", "yes quit it", "yes go ahead",
        "do it", "close it", "quit it", "go ahead", "confirm", "i confirm",
        "haan", "haan ji", "ji haan", "हाँ", "हां", "जी हाँ", "हाँ जी",
        "haan kar do", "haan karo", "हाँ कर दो", "हाँ करो", "हां कर दो", "हां करो",
        "હા", "હા જી", "હા કરો", "હા કરી દો",
    )
}  # fmt: skip


# "yes, close this tab", "yes please quit the app"
_YES_DO = re.compile(
    r"(?:yes|yeah|yep|yup|sure)(?: please)?(?: (?:do|close|quit) (?:it|this|that)"
    r"| (?:close|quit) (?:this|that|the) (?:tab|window|app))?"
)


def is_yes(text: str) -> bool:
    """The whole utterance is a plain yes ("yes but wait" is not)."""
    s = _norm(clean_transcript(text))
    s = _TRAIL.sub("", _LEAD.sub("", s)).strip()
    parts = s.split()
    return (
        s in _YES_WORDS
        or _YES_DO.fullmatch(s) is not None
        or (len(parts) > 1 and set(parts) <= _YES_WORDS)  # "yeah, yeah, yeah. yes, yes"
    )


def yes_fits(text: str, key: str) -> bool:
    """What a yes names is what the prompt does: "close this tab" never
    approves quitting the app (key "q"), nor "quit it" closing a tab ("w").
    A yes that names neither fits both."""
    words = set(_norm(clean_transcript(text)).split())
    return not words & ({"tab", "window"} if key == "q" else {"quit", "app"})


def is_stop(text: str) -> bool:
    s = _norm(clean_transcript(text))
    s = _TRAIL.sub("", _LEAD.sub("", s)).strip()
    if s in _STOP_WORDS:
        return True
    # "stop, stop" / "arrête arrête"
    parts = s.split()
    return len(parts) > 1 and len(set(parts)) == 1 and parts[0] in _STOP_WORDS


_NO = "|".join(_norm(w) for w in ("no", "nahi", "nahin", "नो", "नहीं", "નો", "નહીં", "ના"))
_WAIT = "|".join(
    _norm(w)
    for w in (
        "wait", "hold on", "ruko", "ruk jao", "rukiye", "रुको", "रुक जाओ", "रुकिए", "वेट",
        "ઊભો રે", "ઊભા રહો", "રોકો", "વેઇટ", "વેઈટ",
    )
)  # fmt: skip
_HOLD = re.compile(rf"(?:(?:{_NO}) )*(?:{_WAIT})(?: (?:{_NO}|{_WAIT}))*|(?:{_NO})(?: (?:{_NO})){{2,}}")


def is_hold(text: str) -> bool:
    """The whole utterance only says to hold on: "wait, wait", "ruko", "no no
    no". One or two no's may answer a question, and "stop it" may mean the
    video: neither is here."""
    s = _norm(clean_transcript(text))
    return _HOLD.fullmatch(_TRAIL.sub("", _LEAD.sub("", s)).strip()) is not None
