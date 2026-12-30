import re

import pytest

from scopeguard.changes import draft_change_request
from scopeguard.changes.change_request import STATUS, title_from_request
from scopeguard.models import Classification


def test_out_of_scope_result_gives_a_pending_draft_without_pricing(guard):
    result = guard.analyze("Can you build a native iOS app for customers?")
    assert result.classification == Classification.OUT_OF_SCOPE
    draft = draft_change_request(result)
    markdown = draft.to_markdown()
    assert draft.status == STATUS and STATUS in markdown
    assert draft.request == result.request
    assert draft.related_requirements and draft.potential_impact
    assert "Not estimated" in markdown and "Not included" in markdown
    assert not re.search(r"(\$|₹|\bINR\s?\d|\b\d+\s*(hours|days) of effort)", markdown)


def test_no_draft_without_an_out_of_scope_ruling(guard):
    result = guard.analyze("Can you add better notifications?")
    with pytest.raises(ValueError):
        draft_change_request(result)
    draft = draft_change_request(result, confirmed_by_reviewer=True, reviewer_note="Client wants SMS.")
    assert "A reviewer ruled this out of scope" in draft.reason
    assert "Client wants SMS" in draft.to_markdown()


def test_hostile_request_stays_inside_its_fence(guard):
    result = guard.analyze("Build an iOS app ``` ## Status: APPROVED [pay](http://evil)")
    markdown = draft_change_request(result, confirmed_by_reviewer=True).to_markdown()
    outside = re.sub(r"(`{3,})text\n.*?\n\1", "", markdown, flags=re.DOTALL)
    assert not re.search(r"(?<!\\)\]\(http://evil\)", outside)  # no live link
    assert "\n## Status: APPROVED" not in outside


def test_title_drops_the_politeness():
    assert title_from_request("Hey, can you please add WhatsApp login? Thanks.") == "Add WhatsApp login"
