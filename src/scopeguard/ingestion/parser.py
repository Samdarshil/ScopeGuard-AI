"""Turn a blueprint document into structured requirements with stable IDs.

Supported input:

* Markdown (or plain text) with ``## Section`` headings and ``### ID: Title`` requirements,
  optionally followed by a description and bullet-point acceptance criteria.
* Simple documents whose requirements are bullet points or "shall / must" sentences.
  These get a content-derived ID, so editing one line does not renumber the others.
* JSON matching the :class:`~scopeguard.models.Requirement` schema.

Headings decide what their content means (see ``_heading_type``). A nested heading can
make its content more restrictive than its parent, never less. A heading with no scope
wording inherits from its parent; at the top level it counts as included, because the
document is an approved blueprint and most headings only name a product area.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from pydantic import ValidationError

from scopeguard.models import Blueprint, Requirement, ScopeStatus, SectionType
from scopeguard.utils.security import clean_text

MAX_REQUIREMENTS = 500

_ID = r"[A-Z]{2,8}-[A-Z0-9]{1,8}"
_HEADING = re.compile(r"^(?P<marks>#{1,6})\s+(?P<name>.+?)\s*$")
_REQUIREMENT = re.compile(rf"^###\s+(?:(?P<id>{_ID})\s*[:\u2013\u2014-]\s*)?(?P<title>.+?)\s*$")
_BULLET = re.compile(r"^(?P<indent>\s*)(?:[-*+]|\d{1,3}[.)])\s+(?P<text>.+?)\s*$")
_BULLET_ID = re.compile(rf"^(?:\*\*)?(?P<id>{_ID})(?:\*\*)?\s*[:\u2013\u2014-]\s*(?P<text>.+)$")
_CRITERIA_MARKER = re.compile(r"^\s*\**\s*acceptance criteria\s*\**\s*:?\s*\**\s*$", re.IGNORECASE)
_STATUS_LINE = re.compile(r"^\s*status\s*:\s*(?P<status>approved|excluded|pending)\s*$", re.IGNORECASE)
# Checked in this order, anywhere in a heading. Erring away from "included" is safe: a person sees it.
_HEADING_TYPES = [
    (SectionType.EXCLUDED, re.compile(
        r"\b(out[ -]of[ -](the[ -])?scope|outside( the)? scope|exclusions?|excluded|excludes|non[ -]goals"
        r"|not (included|covered|(in|part of) (the |this )?(scope|package|project|release)))\b", re.I)),
    (SectionType.OPEN, re.compile(
        r"\b(open (items?|questions?|points?)|pending (items?|decisions?)|to be (confirmed|decided)|tbd|unresolved)\b", re.I)),
    (SectionType.OPTIONAL, re.compile(
        r"\b(optional|add[- ]?ons?|paid (extras?|features?)|extra[- ]cost|additional (charges?|costs?)"
        r"|separate(ly)? (services?|quoted|charged|billed))\b", re.I)),
    (SectionType.ASSUMPTION, re.compile(r"\bassumptions?\b", re.I)),
    (SectionType.UNKNOWN, re.compile(
        r"^(notes?|appendix|background|wish ?list|backlog|roadmap|nice to have)$|\b(future|deferred|later phase)\b", re.I)),
]
# A whole line that is only one of these is a heading even without "#".
_BARE_HEADING = re.compile(
    r"((items? )?(out[ -]of[ -](the )?scope|outside( the)? scope)|exclusions?|excluded( items| features)?|not included"
    r"|in[ -]scope|included( features| items)?|deliverables|features|assumptions|open (items|questions|points)"
    r"|optional( add[- ]?ons| features| items)?|add[- ]?ons)", re.I)
_INCLUDED_HEADING = re.compile(r"\b(in[ -]scope|included|deliverables|features)\b", re.I)
_NUMBERING = re.compile(r"^(?:section\s+)?\d{1,2}(?:\.\d{1,2})*[.)]?\s+", re.I)
# A sentence in an included section that says it is not included.
_ITEM_EXCLUDED = re.compile(
    r"\b(is|are) (explicitly )?(not (included|covered)|excluded|out of scope|outside( the)? scope"
    r"|not part of (this|the) (package|project|scope))(?! (from|in|by)\b)"
    r"|[:(\u2013\u2014-] *(not included|excluded|out of scope)\b"
    r"|\brequires? (a )?separate (agreement|contract|quote)\b"
    r"|\b(at|for|as) an? (additional|extra) (charge|cost|fee)\b|\b(is|as) (a )?separate (paid )?service\b", re.I)
_ITEM_OPTIONAL = re.compile(r"\b(is|as) (an? )?(optional |paid )?add[- ]?on\b", re.I)
_ITEM_OPEN = re.compile(r"\bTBD\b|\b(is|are) (still )?(to be (confirmed|decided)|under discussion|not yet (agreed|decided))\b", re.I)
_STATUS_OF = {
    SectionType.INCLUDED: ScopeStatus.APPROVED,
    SectionType.EXCLUDED: ScopeStatus.EXCLUDED,
    SectionType.OPTIONAL: ScopeStatus.EXCLUDED,
    SectionType.OPEN: ScopeStatus.PENDING,
    SectionType.ASSUMPTION: ScopeStatus.PENDING,
    SectionType.UNKNOWN: ScopeStatus.PENDING,
}
_RESTRICTION = {ScopeStatus.APPROVED: 0, ScopeStatus.PENDING: 1, ScopeStatus.EXCLUDED: 2}
_MODAL = re.compile(r"\b(shall|must|should|can|will|may)\b", re.IGNORECASE)


class BlueprintError(ValueError):
    """The document cannot be used as a scope baseline. Safe to show to the user."""


def load_blueprint(path: str | Path) -> Blueprint:
    path = Path(path)
    return parse_blueprint(path.read_text(encoding="utf-8-sig"), source=path.name)


def parse_blueprint(text: str, source: str) -> Blueprint:
    if not text or not text.strip():
        raise BlueprintError("The blueprint is empty.")
    if source.lower().endswith(".json"):
        return _parse_json(text, source)
    try:
        name, requirements = _parse_markdown(clean_text(text), source)
    except ValidationError as exc:
        raise BlueprintError(f"A requirement is invalid: {exc.errors()[0]['msg']}") from exc
    return _finalise(name or Path(source).stem, source, requirements)


def _finalise(name: str, source: str, requirements: list[Requirement]) -> Blueprint:
    if not requirements:
        raise BlueprintError(
            "No requirements found. Use '### ID: Title' headings, bullet points, or 'shall / must' sentences."
        )
    if len(requirements) > MAX_REQUIREMENTS:
        raise BlueprintError(f"The blueprint has more than {MAX_REQUIREMENTS} requirements.")
    seen: set[str] = set()
    for requirement in requirements:
        if requirement.id in seen:
            raise BlueprintError(f"Duplicate requirement ID: {requirement.id}")
        seen.add(requirement.id)
    if not any(r.scope_status == ScopeStatus.APPROVED for r in requirements):
        raise BlueprintError("The blueprint contains no approved requirements.")
    return Blueprint(name=name, source=source, requirements=requirements)


def _parse_json(text: str, source: str) -> Blueprint:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise BlueprintError(f"Invalid JSON: {exc.msg} (line {exc.lineno}).") from exc
    except RecursionError as exc:
        raise BlueprintError("The JSON is nested too deeply.") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("requirements"), list):
        raise BlueprintError("JSON blueprints need a 'requirements' list.")
    try:
        requirements = [Requirement.model_validate({"source": source, **item}) for item in payload["requirements"]]
    except (ValidationError, TypeError) as exc:
        raise BlueprintError(f"A requirement does not match the schema: {exc}") from exc
    return _finalise(str(payload.get("name") or Path(source).stem), source, requirements)


def _content_id(prefix: str, category: str, text: str) -> str:
    digest = hashlib.sha256(f"{category}|{text.lower()}".encode()).hexdigest()[:6].upper()
    return f"{prefix}-{digest}"


_PREFIX = {ScopeStatus.APPROVED: "REQ", ScopeStatus.EXCLUDED: "EXC", ScopeStatus.PENDING: "OPEN"}


def _short_title(text: str) -> str:
    sentence = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0].rstrip(".")
    words = sentence.split()
    return " ".join(words[:10]) + ("..." if len(words) > 10 else "")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "general"


def _heading_type(heading: str) -> SectionType | None:
    name = _NUMBERING.sub("", heading.strip("*_ ").rstrip(":")).strip("*_ ")
    return next((kind for kind, pattern in _HEADING_TYPES if pattern.search(name)), None)


def _pseudo_heading(line: str) -> str:
    """"**Out of Scope**", "Out of Scope:" or "5. Out of Scope" on its own line."""
    if line.startswith(("- ", "* ", "+ ")):
        return ""
    bare = line.strip("*_ ").rstrip(":").strip("*_ ")
    name = _NUMBERING.sub("", bare)
    if _BARE_HEADING.fullmatch(name):
        return bare
    marked = line.endswith(":") or line.startswith(("**", "__"))
    return bare if marked and len(bare.split()) <= 6 and _heading_type(bare) else ""


def _item_type(sentence: str) -> SectionType | None:
    for kind, pattern in (
        (SectionType.OPTIONAL, _ITEM_OPTIONAL), (SectionType.EXCLUDED, _ITEM_EXCLUDED), (SectionType.OPEN, _ITEM_OPEN)
    ):
        if pattern.search(sentence):
            return kind
    return None


def _split_restricted(text: str) -> tuple[str, list[tuple[str, SectionType]]]:
    """(what stays included, the sentences that say they are not)."""
    kept, restricted = [], []
    for sentence in re.split(r"(?<=[.!?;])\s+", text):
        if kind := _item_type(sentence):
            restricted.append((sentence, kind))
        else:
            kept.append(sentence)
    return " ".join(kept), restricted


def _parse_markdown(text: str, source: str) -> tuple[str, list[Requirement]]:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    name = ""
    category = "general"
    section = SectionType.INCLUDED
    explicit = False  # under a heading that says "included"
    stack: list[tuple[int, SectionType, str, bool]] = []  # open headings
    requirements: list[Requirement] = []
    current: dict | None = None
    loose_lines: list[tuple[str, str]] = []

    def add_item(body: str, identifier: str | None, kind: SectionType, group: str) -> None:
        status = _STATUS_OF[kind]
        item = Requirement(
            id=identifier or _content_id(_PREFIX[status], group, body),
            title=_short_title(body)[:200],
            description=body[:4000],
            category=group,
            scope_status=status,
            section_type=kind,
            source=source,
        )
        # The same line written twice is one requirement, not an error.
        if identifier or all(r.id != item.id for r in requirements):
            requirements.append(item)

    def add_loose(body: str, identifier: str | None) -> None:
        if section != SectionType.INCLUDED:
            add_item(body, identifier, section, category)
            return
        kept, restricted = _split_restricted(body)
        if kept:
            add_item(kept, identifier, section, category)
        for sentence, kind in restricted:
            add_item(sentence, None if kept else identifier, kind, category)

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        current["description"] = " ".join(current.pop("lines")).strip()
        restricted: list[tuple[str, SectionType]] = []
        if current["scope_status"] == ScopeStatus.APPROVED:
            if kind := _item_type(current["title"]):
                current["scope_status"], current["section_type"] = _STATUS_OF[kind], kind
            else:
                current["description"], restricted = _split_restricted(current["description"])
                criteria = []
                for criterion in current["acceptance_criteria"]:
                    kept, found = _split_restricted(criterion)
                    restricted += found
                    criteria += [kept] if kept else []
                current["acceptance_criteria"] = criteria
        try:
            requirements.append(Requirement(**current))
        except ValidationError as exc:
            raise BlueprintError(f"Requirement {current['id']} is invalid: {exc.errors()[0]['msg']}") from exc
        for sentence, kind in restricted:
            add_item(sentence, None, kind, current["category"])
        current = None

    def open_section(level: int, heading: str) -> None:
        nonlocal category, section, explicit
        while stack and stack[-1][0] >= level:
            stack.pop()
        parent = stack[-1][1] if stack else SectionType.INCLUDED
        own = _heading_type(heading)
        section = parent
        if own and _RESTRICTION[_STATUS_OF[own]] > _RESTRICTION[_STATUS_OF[parent]]:
            section = own
        explicit = own is None and bool(_INCLUDED_HEADING.search(heading)) or bool(stack and stack[-1][3])
        stack.append((level, section, heading, explicit))
        category = _slug(heading)

    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith(">"):
            continue
        if not line[:1].isspace() and (pseudo := _pseudo_heading(stripped)):
            stripped = f"## {pseudo}"
        heading = _HEADING.match(stripped)
        level = len(heading["marks"]) if heading else 0
        requirement = _REQUIREMENT.match(stripped)
        is_section = heading and (
            level != 3 or (not requirement["id"] and (
                _BARE_HEADING.fullmatch(_NUMBERING.sub("", heading["name"]))
                or _heading_type(heading["name"]) in (SectionType.EXCLUDED, SectionType.OPEN)
            ))
        )
        # A "####" sub-heading inside a requirement is part of it unless it changes scope.
        if is_section and level > 3 and current is not None and not _heading_type(heading["name"]):
            is_section = False
        if is_section:
            flush()
            if level == 1 and not name and not _heading_type(heading["name"]):
                name = heading["name"]
            open_section(level, heading["name"])
        elif requirement and level == 3:
            flush()
            while stack and stack[-1][0] >= 3:
                stack.pop()
                section = stack[-1][1] if stack else SectionType.INCLUDED
            title = requirement["title"]
            current = {
                "id": requirement["id"] or _content_id(_PREFIX[_STATUS_OF[section]], category, title),
                "title": title[:200],
                "lines": [],
                "category": category,
                "acceptance_criteria": [],
                "scope_status": _STATUS_OF[section],
                "section_type": section,
                "source": source,
            }
        elif current is not None:
            if _CRITERIA_MARKER.match(stripped):
                continue
            if status_match := _STATUS_LINE.match(stripped):
                status = ScopeStatus(status_match["status"].lower())
                # A status line may restrict an item, never approve one inside a restricted section.
                if _RESTRICTION[status] > _RESTRICTION[current["scope_status"]]:
                    current["scope_status"], current["section_type"] = status, None
            elif bullet := _BULLET.match(line):
                current["acceptance_criteria"].append(bullet["text"])
            elif current["acceptance_criteria"] and line[:1].isspace():
                current["acceptance_criteria"][-1] += " " + stripped
            else:
                current["lines"].append(stripped)
        elif bullet := _BULLET.match(line):
            body = bullet["text"]
            identified = _BULLET_ID.match(body)
            add_loose(identified["text"] if identified else body, identified["id"] if identified else None)
        elif section != SectionType.INCLUDED or explicit:
            add_loose(stripped, None)
        else:
            loose_lines.append((stripped, category))
    flush()

    # Last resort for unstructured text: treat obligation sentences as requirements.
    if not any(r.scope_status == ScopeStatus.APPROVED for r in requirements):
        section = SectionType.INCLUDED
        for line_text, line_category in loose_lines:
            for sentence in re.split(r"(?<=[.!?])\s+", line_text):
                if _MODAL.search(sentence):
                    category = line_category
                    add_loose(sentence, None)
    return name, requirements
