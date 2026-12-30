"""Short, auditable explanations assembled from the evidence and signals."""

from __future__ import annotations

from scopeguard.models import Classification, Evidence, ScopeStatus, Signal


def compose_reason(
    final: Classification, suggested: Classification, evidence: list[Evidence], signals: list[Signal]
) -> str:
    if not evidence:
        if any(s.code == "NON_LATIN_TEXT" for s in signals):
            return "The request could not be matched to the scope because the local models cannot read its script."
        return "Nothing in the approved scope is clearly related to this request."
    approved = [e for e in evidence if e.status == ScopeStatus.APPROVED]
    if not approved:
        anchor = evidence[0]
        lead = f"The closest item is {anchor.requirement_id} ({anchor.status}): \"{anchor.excerpt}\""
    else:
        anchor = approved[0]
        lead = f"The closest approved requirement is {anchor.requirement_id}: \"{anchor.excerpt}\""

    if final == Classification.IN_SCOPE:
        return (
            f"{anchor.requirement_id} covers this: \"{anchor.excerpt}\" "
            "No new channel, format, limit or exclusion was detected."
        )
    wanted = {suggested.value}
    if final == Classification.AMBIGUOUS:
        wanted.add(Classification.AMBIGUOUS.value)
    findings = [s.message for s in signals if s.direction in wanted]
    if not findings:
        if suggested == Classification.OUT_OF_SCOPE:
            findings = ["The request goes beyond what this requirement states."]
        elif suggested == Classification.IN_SCOPE:
            findings = ["The wording is close to this requirement, but that is not enough to confirm coverage."]
        else:
            findings = ["The wording does not settle whether this requirement covers it."]
    return " ".join([lead, *findings])


def clarifying_questions(evidence: list[Evidence], signals: list[Signal]) -> list[str]:
    codes = {s.code for s in signals}
    ids = [e.requirement_id for e in evidence if e.status == ScopeStatus.APPROVED]
    questions = []
    if not evidence:
        questions.append("Which part of the product does this relate to? Nothing in the scope clearly matches.")
    if codes & {"REMOVES_BEHAVIOUR", "NEGATED_REQUEST"}:
        questions.append("Should approved behaviour stop or change, or is something else being asked for?")
    if "WIDENS_ACCESS" in codes:
        questions.append("Who exactly should get this access, and has the client's security owner agreed?")
    if "PARTLY_UNSUPPORTED" in codes:
        questions.append("Can the unsupported part be handled as a separate change request?")
    if "VAGUE_WORDING" in codes:
        questions.append("What exactly should behave differently, and how will we check that it is done?")
    for item in (e for e in evidence if e.status == ScopeStatus.PENDING):
        questions.append(f"Should {item.requirement_id} ({item.title}) be agreed and added to the approved scope?")
    if ids:
        questions.append(f"Is this expected as part of {' / '.join(ids[:2])}, or is it an addition?")
    return questions[:3]


def recommended_action(final: Classification, evidence: list[Evidence]) -> str:
    ids = [e.requirement_id for e in evidence if e.status == ScopeStatus.APPROVED]
    if final == Classification.IN_SCOPE:
        covered = " / ".join(ids[:2]) or "the approved scope"
        return f"Treat as covered by {covered}. Confirm the client's expectation matches the acceptance criteria."
    if final == Classification.OUT_OF_SCOPE:
        return (
            "Do not start work. Review the change request draft; the project manager and client must approve it "
            "before it enters scope."
        )
    return "Do not commit either way. Ask the clarifying questions, then a project manager decides."
