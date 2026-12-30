"""Drives the Streamlit script itself, without a browser."""

import pytest
from streamlit.testing.v1 import AppTest

from scopeguard.config import PROJECT_ROOT


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("SCOPEGUARD_EMBEDDING_BACKEND", "tfidf")
    monkeypatch.setenv("LLM_PROVIDER", "none")
    tested = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=60)
    tested.run()
    return tested


def click(app, label):
    next(b for b in app.button if b.label == label).click()
    app.run()


def test_app_starts_with_the_sample_project(app):
    assert not app.exception
    assert [t.label for t in app.tabs][:5] == ["Overview", "Blueprint", "Analyze", "Evaluation", "Methodology"]


def test_analysis_shows_a_recommendation_and_a_draft(app):
    app.text_area(key="request_text").input("Can you build a native iOS app for customers?")
    click(app, "Analyze request")
    assert not app.exception
    assert "OUT OF SCOPE" in app.error[0].value and "human approval required" in app.error[0].value
    click(app, "Generate change request draft")
    assert any("pending human review" in m.value for m in app.markdown)


def test_empty_request_shows_a_message(app):
    click(app, "Analyze request")
    assert not app.exception
    assert "Enter a change request" in app.error[0].value
