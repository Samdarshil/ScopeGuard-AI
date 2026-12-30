import numpy as np
import pytest

from scopeguard.classification.baselines import ThresholdBaseline
from scopeguard.classification.combiner import FEATURES, HybridCombiner, describe
from scopeguard.classification.context import build_context
from scopeguard.classification.guardrails import apply_guardrails
from scopeguard.classification.signals import detect_signals, quantities
from scopeguard.models import Classification, Signal
from scopeguard.retrieval import HybridRetriever, TfidfEmbedder
from scopeguard.utils.security import validate_request

IN, OUT, AMB = Classification.IN_SCOPE, Classification.OUT_OF_SCOPE, Classification.AMBIGUOUS


@pytest.fixture(scope="module")
def retriever(sample_blueprint):
    return HybridRetriever(sample_blueprint, TfidfEmbedder())


def observe(retriever, text):
    context = build_context(validate_request(text), retriever)
    return context, detect_signals(context)


def codes(retriever, text):
    return {s.code for s in observe(retriever, text)[1]}


@pytest.mark.parametrize(
    "text, code",
    [
        ("Can you add WhatsApp OTP login?", "NEW_VARIANT"),
        ("Lock the account for 30 minutes after failed attempts", "VALUE_CONFLICT"),
        ("Allow unlimited failed login attempts", "CHANGES_APPROVED_BEHAVIOUR"),
        ("Can you add better notifications?", "VAGUE_WORDING"),
        ("The CSV export is not working", "DEFECT_REPORT"),
        ("We need live chat support on the site", "EXCLUSION_MATCH"),
        ("It's just a small change: add CSV export", "SMALL_CHANGE_FRAMING"),
        ("Stop sending order confirmation emails", "REMOVES_BEHAVIOUR"),
        ("We do not want order emails", "NEGATED_REQUEST"),
        ("Let customers see other companies' orders", "WIDENS_ACCESS"),
    ],
)
def test_signals_fire(retriever, text, code):
    assert code in codes(retriever, text)


@pytest.mark.parametrize(
    "text",
    ["Users should be able to log in with email and password", "Admins can deactivate a product we no longer sell"],
)
def test_plain_approved_requests_raise_no_warning(retriever, text):
    _, signals = observe(retriever, text)
    assert [s for s in signals if s.direction != "INFO"] == []


def test_small_change_framing_does_not_change_what_is_matched(retriever):
    plain, _ = observe(retriever, "Add Google login")
    framed, _ = observe(retriever, "Just add Google login, it's a small change")
    assert [h.requirement.id for h in plain.anchors] == [h.requirement.id for h in framed.anchors]


def test_quantities_share_a_unit():
    assert quantities("after half an hour") == quantities("after 30 minutes") == {"duration": {30.0}}
    assert quantities("up to 2 gb") == {"size": {2048.0}}


@pytest.mark.parametrize(
    "confidence, threshold, expected",
    [(0.54, 0.55, AMB), (0.55, 0.55, IN), (0.90, 0.95, AMB)],
)
def test_confidence_threshold(retriever, confidence, threshold, expected):
    context, signals = observe(retriever, "Users should be able to log in with email and password")
    decision = apply_guardrails(IN, confidence, context, signals, threshold)
    assert decision.classification == expected
    assert decision.needs_human_review == (expected == AMB)


@pytest.mark.parametrize("code", ["NEW_VARIANT", "VALUE_CONFLICT", "REMOVES_BEHAVIOUR", "WIDENS_ACCESS"])
def test_contradicting_signals_block_in_scope(retriever, code):
    context, _ = observe(retriever, "Users should be able to log in with email and password")
    signal = Signal(code=code, message="m", direction="AMBIGUOUS")
    assert apply_guardrails(IN, 0.99, context, [signal], 0.5).classification == AMB
    assert apply_guardrails(OUT, 0.99, context, [signal], 0.5).classification == OUT


def test_missing_evidence_is_escalated(retriever):
    context, signals = observe(retriever, "qqqq zzzz xxxx")
    decision = apply_guardrails(OUT, 0.99, context, signals, 0.5)
    assert decision.classification == AMB and any("weak" in r for r in decision.escalation_reasons)


def test_guardrails_never_upgrade_to_a_firm_answer(retriever):
    context, signals = observe(retriever, "Stop sending emails to other customers")
    assert apply_guardrails(AMB, 0.99, context, signals, 0.0).classification == AMB


def test_non_latin_request_goes_to_a_person(retriever):
    context, signals = observe(retriever, "कृपया लॉगिन जोड़ें")
    assert apply_guardrails(IN, 0.99, context, signals, 0.0).classification == AMB


def toy_training():
    rng = np.random.default_rng(0)
    features, labels = [], []
    for column, label in ((0, IN), (3, OUT), (5, AMB)):
        for _ in range(12):
            row = rng.random(len(FEATURES)) * 0.1
            row[column] = 1.0
            features.append(row)
            labels.append(label)
    return np.array(features), labels


def test_combiner_learns_and_reports_what_drove_the_score():
    features, labels = toy_training()
    combiner = HybridCombiner().fit(features, labels)
    probe = np.zeros(len(FEATURES))
    probe[3] = 1.0
    scores = combiner.predict_proba(probe)
    assert max(scores, key=scores.get) == OUT
    assert sum(scores.values()) == pytest.approx(1.0)
    assert combiner.contributions(probe, OUT)[0][0] == "new_variant"
    assert describe("new_variant", probe).endswith(": yes")


def test_combiner_needs_every_class():
    with pytest.raises(ValueError, match="AMBIGUOUS"):
        HybridCombiner().fit(np.zeros((2, len(FEATURES))), [IN, OUT])


def test_threshold_baseline_finds_separating_cuts():
    scores = [0.1, 0.2, 0.5, 0.55, 0.8, 0.9]
    labels = [OUT, OUT, AMB, AMB, IN, IN]
    baseline = ThresholdBaseline().fit(scores, labels)
    assert [baseline.predict(s) for s in scores] == labels
