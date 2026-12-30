"""Text normalisation shared by lexical retrieval and signal analysis."""

from __future__ import annotations

import re
from functools import lru_cache

import snowballstemmer

_STEMMER = snowballstemmer.stemmer("english")

# Multi-word and spelling variants collapsed to one token before tokenising.
_REWRITES = [
    (r"\b(sign|log)(?:s|ed|ing)?[ -]?in(?:to)?\b", "login"),
    (r"\blogins?\b", "login"),
    (r"\bsign(?:s|ed|ing)?[ -]?up\b", "signup"),
    (r"\b(sign|log)(?:s|ed|ing)?[ -]?out\b", "logout"),
    (r"\be-?mail", "email"),
    (r"\bwhats[ -]?app\b", "whatsapp"),
    (r"\breal[ -]?time\b", "realtime"),
    (r"\b(two|2)[ -](factor|step)( authentication| verification)?\b", "2fa"),
    (r"\b2[ -]fa\b|\bmfa\b", "2fa"),
    (r"\bone[ -]time (password|passcode|code|pin)\b", "otp"),
    (r"\bsingle[ -]sign[ -]on\b", "sso"),
    (r"\bcash[ -]on[ -]delivery\b", "cod"),
    (r"\bnet[ -]banking\b", "netbanking"),
    (r"\bdark[ -](mode|theme)\b", "darkmode"),
]
_REWRITES = [(re.compile(p), r) for p, r in _REWRITES]

# Romanised Hindi mixed into English ("Hinglish"). This is a small lookup table,
# not translation: it covers common request phrasing only.
_HINGLISH = {
    "bhi": "also", "aur": "and", "chahiye": "need", "chahie": "need", "bas": "just", "sirf": "only",
    "chhota": "small", "chota": "small", "liye": "for", "mein": "in", "pe": "when", "par": "on",
    "hone": "", "hai": "", "hain": "", "ho": "", "kar": "", "karo": "", "karna": "", "karne": "",
    "dijiye": "", "dena": "", "de": "", "sa": "", "si": "", "ko": "", "ka": "", "ki": "", "ke": "",
    "wala": "", "wali": "", "waala": "", "kya": "", "se": "from", "jab": "when", "agar": "if",
    "naya": "new", "nayi": "new", "thoda": "bit", "zyada": "more", "jyada": "more",
    "behtar": "better", "accha": "good", "acha": "good", "banao": "make", "bana": "make",
    "bhej": "send", "bhejo": "send", "bhejna": "send", "jaana": "", "jana": "", "jaye": "",
    "sakte": "can", "sakta": "can", "sake": "can", "apna": "own", "apne": "own", "lekin": "but",
}
_HINGLISH_MARKERS = {
    "bhi", "kar", "karo", "karne", "karna", "chahiye", "hai", "mein", "ke", "ka", "ki", "ko",
    "hone", "pe", "bana", "bas", "liye", "wala", "bhej", "jaana",
}

# Phrases that try to make a request sound small. They say nothing about scope.
_FRAMING = re.compile(
    r"\b(it'?s )?(just )?(a |an )?(very )?(small|tiny|minor|quick|simple|little) (change|one|thing|tweak|addition|update)\b"
    r"|\bbasically (the )?same( thing| feature| authentication)?\b"
    r"|\bshould(n'?t| not) take (long|much)\b"
    r"|\b(it'?s )?(trivial|super easy|really easy|an easy (one|change))\b"
    r"|\bbas (ek )?(chhota|chota) sa (change|kaam) hai\b"
    r"|\bjust\b",
    re.IGNORECASE,
)

_STOPWORDS_RAW = """
a an the and or to of for in on at by with from as is are am be been being was were will would can could
shall should may might must do does did done have has had get gets got give you your we our us they their
them i me my it its this that these those there here also please pls kindly add adding need needs needed
want wants like let lets make makes making allow allows able enable so too very now then when where how
what which who whom if but not no yes some any all each every more most other another new feature option
ability support user users people someone somebody thing things one way just small quick simple tiny minor
basically same change changes etc system portal website site right well currently already actually since
because really much such only own about into onto over under via per within after before once still even
hey hi hello thanks thank ok okay
""".split()
STOPWORDS = frozenset(_STEMMER.stemWords(_STOPWORDS_RAW)) | frozenset(_STOPWORDS_RAW)

# Domain synonyms, applied to stems on both the request and the requirement side.
_SYNONYMS_RAW = {
    "download": "export", "find": "search", "lookup": "search", "item": "product", "shopper": "customer",
    "buyer": "customer", "client": "customer", "administrator": "admin", "purchase": "order",
    "spreadsheet": "csv", "edit": "update", "amend": "update", "modify": "update", "wrong": "invalid",
    "incorrect": "invalid", "past": "history", "previous": "history", "idle": "inactivity",
    "invitation": "invite", "forgets": "forgot", "forgotten": "forgot", "notify": "notification",
    "cancellation": "cancel", "upload": "import",
}
_SYNONYMS = {_STEMMER.stemWord(k): _STEMMER.stemWord(v) for k, v in _SYNONYMS_RAW.items()}


def is_hinglish(text: str) -> bool:
    tokens = re.findall(r"[a-z]+", text.lower())
    return len(_HINGLISH_MARKERS.intersection(tokens)) >= 2


def normalize(text: str) -> str:
    """Lower-case, unify spelling variants and translate common Hinglish words."""
    out = text.lower().replace("\u2019", "'")
    if is_hinglish(out):
        out = re.sub(r"[a-z]+", lambda m: _HINGLISH.get(m.group(0), m.group(0)), out)
    for pattern, replacement in _REWRITES:
        out = pattern.sub(replacement, out)
    return re.sub(r"\s+", " ", out).strip()


def find_framing(text: str) -> list[str]:
    return [m.group(0).strip() for m in _FRAMING.finditer(text) if m.group(0).strip()]


def strip_framing(normalized: str) -> str:
    return re.sub(r"\s+", " ", _FRAMING.sub(" ", normalized)).strip(" ,.-") or normalized


@lru_cache(maxsize=20000)
def stem(token: str) -> str:
    stemmed = _STEMMER.stemWord(token)
    return _SYNONYMS.get(stemmed, stemmed)


def content_terms(text: str) -> list[str]:
    """Stemmed, de-duplicated, meaning-bearing terms of an already normalised text."""
    terms: list[str] = []
    for token in re.findall(r"[a-z0-9]+", text):
        if token in STOPWORDS or len(token) < 2:
            continue
        term = stem(token)
        if term in STOPWORDS or term in terms:
            continue
        terms.append(term)
    return terms
