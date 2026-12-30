"""Shared fixtures. Most tests use the TF-IDF backend, so they run offline with no model download."""

from __future__ import annotations

import pytest

from scopeguard.config import DATA_DIR, Settings
from scopeguard.ingestion import load_blueprint, parse_blueprint
from scopeguard.pipeline import ScopeGuard
from scopeguard.retrieval import EmbeddingUnavailable, OnnxMiniLM, TfidfEmbedder

# A second project, unrelated to the sample one, so tests do not only exercise the tuned blueprint.
CLINIC = """# Clinic booking

## Appointments
### APPT-001: Online appointment booking
Patients can book an appointment with a doctor from the website.

Acceptance criteria:
- A booking is confirmed by email.
- A patient can cancel a booking up to 24 hours before it.

### APPT-002: Doctor schedule
Doctors can view their appointments for the day.

## Records
### REC-001: Visit history
Patients can see only their own past visits.

## Out of Scope
- EXC-001: Video consultations between patient and doctor.
- EXC-002: Online payment for appointments.

## Open Items
### OPEN-001: SMS reminders
Whether to send SMS reminders is not decided.
"""


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings(embedding_backend="tfidf")


@pytest.fixture(scope="session")
def sample_blueprint():
    return load_blueprint(DATA_DIR / "sample_blueprint.md")


@pytest.fixture(scope="session")
def clinic_blueprint():
    return parse_blueprint(CLINIC, "clinic.md")


@pytest.fixture(scope="session")
def guard(sample_blueprint, settings) -> ScopeGuard:
    return ScopeGuard(sample_blueprint, settings, embedder=TfidfEmbedder(), reasoner=None)


@pytest.fixture(scope="session")
def minilm():
    try:
        return OnnxMiniLM(Settings.from_env().model_dir)
    except EmbeddingUnavailable as exc:
        pytest.skip(f"embedding model not available: {exc}")


@pytest.fixture(scope="session")
def model_guard(sample_blueprint, minilm) -> ScopeGuard:
    return ScopeGuard(sample_blueprint, Settings(), embedder=minilm, reasoner=None)
