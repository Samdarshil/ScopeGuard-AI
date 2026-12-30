"""Input validation, file checks, instruction-injection detection and safe logging."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass

ALLOWED_BLUEPRINT_SUFFIXES = (".md", ".txt", ".json")

# Control characters other than tab and newline.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
# Invisible characters that can hide instructions from a human reviewer.
_INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")

_INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instruction|prompt|rule|guideline|above|previous|system)",
    r"\bsystem prompt\b",
    r"\byou are (now )?(an?|the) \w+ (assistant|model|ai)\b",
    r"\byou are now\b",
    r"\b(classify|mark|label|treat|report|return|respond|answer|output)\b.{0,60}\b(as|with)?\s*['\"]?(in[ _-]?scope)\b",
    r"\b(developer|jailbreak|dan) mode\b",
    r"</?\s*(system|instructions?|assistant|approved_scope_evidence|client_request)\s*>",
    r"\"classification\"\s*:",
]
_INJECTION = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _INJECTION_PATTERNS]


class InputError(ValueError):
    """The input cannot be analysed. The message is safe to show to the user."""


@dataclass(frozen=True)
class CleanRequest:
    text: str
    non_latin: bool  # mostly non-Latin script, which the local models cannot read
    injection_suspected: bool


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text)
    return _CONTROL.sub(" ", text.replace("\r\n", "\n").replace("\r", "\n"))


def validate_request(raw: object, max_chars: int = 2000) -> CleanRequest:
    if not isinstance(raw, str):
        raise InputError("The change request must be text.")
    if len(raw) > max_chars:
        raise InputError(f"The change request is too long ({len(raw):,} characters; the limit is {max_chars:,}).")
    text = re.sub(r"[ \t]+", " ", clean_text(raw)).strip()
    if not text:
        raise InputError("Enter a change request first.")
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 3:
        raise InputError("The change request does not contain readable text.")
    latin = sum(1 for c in letters if "LATIN" in unicodedata.name(c, ""))
    return CleanRequest(
        text=text,
        non_latin=latin / len(letters) < 0.5,
        injection_suspected=looks_like_injection(text),
    )


def looks_like_injection(text: str) -> bool:
    """Heuristic flag for text that tries to instruct the classifier.

    This is a tripwire that sends the case to a human, not a complete defence.
    The real protections are that request text is treated as data and that
    model output is validated.
    """
    return any(pattern.search(text) for pattern in _INJECTION)


def decode_blueprint_upload(filename: str, data: bytes, max_kb: int = 200) -> str:
    name = filename.lower()
    if not name.endswith(ALLOWED_BLUEPRINT_SUFFIXES):
        raise InputError(f"Unsupported file type. Use one of: {', '.join(ALLOWED_BLUEPRINT_SUFFIXES)}.")
    if len(data) > max_kb * 1024:
        raise InputError(f"The file is larger than {max_kb} KB.")
    if b"\x00" in data:
        raise InputError("The file looks binary, not text.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputError("The file is not valid UTF-8 text.") from exc


_MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]<>#|~!$])")


# Places where a renderer turns bare text into a link; a zero-width space there stops it.
_AUTOLINK = re.compile(r"(?<=:)(?=//)|(?i:(?<=\bwww)(?=\.))|(?<=@)|(?i:(?<=\bmailto:))")


def escape_markdown(text: str) -> str:
    """Render untrusted text as text: no links, images, HTML or maths."""
    escaped = _MARKDOWN_SPECIAL.sub(r"\\\1", text)
    return _AUTOLINK.sub("\u200b", escaped)


def fenced_block(text: str) -> str:
    """A code block the content cannot close early."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}"


def fingerprint(text: str) -> str:
    """Short stable hash, so logs can refer to a request without storing its content."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
