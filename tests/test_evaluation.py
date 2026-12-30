import json

import pytest

from scopeguard.config import DATA_DIR
from scopeguard.dataset import load_cases
from scopeguard.evaluation.metrics import classification_metrics, ranking_metrics, safety_metrics

IN, OUT, AMB = "IN_SCOPE", "OUT_OF_SCOPE", "AMBIGUOUS"


def test_metrics_match_a_hand_worked_example():
    truth = [IN, IN, OUT, OUT, AMB]
    predicted = [IN, OUT, OUT, OUT, IN]
    result = classification_metrics(truth, predicted)
    assert result["accuracy"] == pytest.approx(3 / 5)
    assert result["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]
    assert result["per_class"][IN] == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2}
    assert result["per_class"][OUT]["f1"] == pytest.approx(0.8)
    assert result["per_class"][AMB]["f1"] == 0.0
    assert result["macro_f1"] == pytest.approx((0.5 + 0.8 + 0.0) / 3)
    safety = safety_metrics(truth, predicted)
    assert (safety["unsafe_accept_count"], safety["false_reject_count"]) == (1, 1)


def test_ranking_metrics_skip_cases_without_a_relevant_requirement():
    result = ranking_metrics([["a", "b", "c"], ["c", "b", "a"], ["a"]], [["a"], ["a"], []])
    assert result["n"] == 2
    assert result["hit@1"] == 0.5 and result["hit@3"] == 1.0
    assert result["mrr"] == pytest.approx((1 + 1 / 3) / 2)


@pytest.mark.parametrize("name", ["test_cases.json", "holdout_cases.json"])
def test_labelled_cases_are_consistent_with_the_blueprint(sample_blueprint, name):
    path = DATA_DIR / name
    if not path.is_file():
        pytest.skip(f"{name} not present")
    cases = load_cases(path)
    known = {r.id for r in sample_blueprint.requirements}
    assert {i for c in cases for i in c.expected_requirement_ids} <= known
    assert {str(c.expected_classification) for c in cases} == {IN, OUT, AMB}
    assert len({c.request.lower() for c in cases}) == len(cases)


def test_held_out_requests_are_new():
    path = DATA_DIR / "holdout_cases.json"
    if not path.is_file():
        pytest.skip("no held-out set")
    seen = {c.request.lower() for n in ("test_cases.json", "demo_scenarios.json") for c in load_cases(DATA_DIR / n)}
    assert not seen & {c.request.lower() for c in load_cases(path)}


def test_duplicate_case_ids_are_rejected(tmp_path):
    case = {"id": "A", "request": "x", "expected_classification": IN}
    path = tmp_path / "c.json"
    path.write_text(json.dumps([case, case]))
    with pytest.raises(ValueError, match="Duplicate"):
        load_cases(path)
