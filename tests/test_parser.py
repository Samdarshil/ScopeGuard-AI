import json

import pytest

from scopeguard.ingestion import BlueprintError, parse_blueprint
from scopeguard.models import ScopeStatus


def test_sections_set_status(clinic_blueprint):
    status = {r.id: r.scope_status for r in clinic_blueprint.requirements}
    assert status == {
        "APPT-001": ScopeStatus.APPROVED,
        "APPT-002": ScopeStatus.APPROVED,
        "REC-001": ScopeStatus.APPROVED,
        "EXC-001": ScopeStatus.EXCLUDED,
        "EXC-002": ScopeStatus.EXCLUDED,
        "OPEN-001": ScopeStatus.PENDING,
    }


def test_requirement_fields_are_extracted(clinic_blueprint):
    booking = clinic_blueprint.get("APPT-001")
    assert booking.title == "Online appointment booking"
    assert booking.description == "Patients can book an appointment with a doctor from the website."
    assert booking.category == "appointments"
    assert booking.source == "clinic.md"
    assert booking.acceptance_criteria == [
        "A booking is confirmed by email.",
        "A patient can cancel a booking up to 24 hours before it.",
    ]


def test_sample_blueprint_counts(sample_blueprint):
    assert [len(sample_blueprint.by_status(s)) for s in ScopeStatus] == [31, 5, 2]


def test_unstructured_text_uses_obligation_sentences_with_stable_ids():
    text = "Users shall log in with email. The team meets on Friday. Admins must export reports."
    first = parse_blueprint(text, "notes.txt")
    assert [r.description for r in first.requirements] == [
        "Users shall log in with email.",
        "Admins must export reports.",
    ]
    edited = parse_blueprint(text.replace("Users shall log in with email.", "Users shall log in with a PIN."), "notes.txt")
    assert first.requirements[1].id == edited.requirements[1].id
    assert first.requirements[0].id != edited.requirements[0].id


def test_json_blueprint():
    payload = {"name": "J", "requirements": [{"id": "AB-1", "title": "Login"}]}
    blueprint = parse_blueprint(json.dumps(payload), "scope.json")
    assert blueprint.name == "J" and blueprint.requirements[0].source == "scope.json"


def test_html_comments_are_not_parsed():
    blueprint = parse_blueprint("### AB-1: Login\nBy email.\n<!--\n### AB-2: Hidden\n-->", "a.md")
    assert [r.id for r in blueprint.requirements] == ["AB-1"]


@pytest.mark.parametrize(
    "text, source, message",
    [
        ("", "a.md", "empty"),
        ("# Title only\n\nNothing to see here.", "a.md", "No requirements"),
        ("### AB-1: One\n### AB-1: Two", "a.md", "Duplicate"),
        ("## Out of Scope\n- Chat", "a.md", "no approved"),
        ("{not json", "a.json", "Invalid JSON"),
        ('{"items": []}', "a.json", "'requirements' list"),
        ('{"requirements": [{"id": "lower", "title": "x"}]}', "a.json", "schema"),
        ('{"requirements": [{"id": "AB-1", "title": "x", "price": 5}]}', "a.json", "schema"),
    ],
)
def test_unusable_documents_are_rejected(text, source, message):
    with pytest.raises(BlueprintError, match=message):
        parse_blueprint(text, source)
