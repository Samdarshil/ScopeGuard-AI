import numpy as np
import pytest

from scopeguard.models import ScopeStatus
from scopeguard.retrieval import BM25, CachedEmbedder, HybridRetriever, TfidfEmbedder


def test_relevant_requirement_ranks_first(sample_blueprint):
    retriever = HybridRetriever(sample_blueprint, TfidfEmbedder())
    assert retriever.search("export the monthly report as CSV", 3)[0].requirement.id == "REP-001"


def test_scores_are_sorted_and_cover_every_requirement(sample_blueprint):
    results = HybridRetriever(sample_blueprint, TfidfEmbedder()).score_all("password reset link")
    assert len(results) == len(sample_blueprint.requirements)
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


def test_status_filter_and_verbatim_excerpt(clinic_blueprint):
    retriever = HybridRetriever(clinic_blueprint, TfidfEmbedder())
    hits = retriever.search("video consultations", 5, ScopeStatus.EXCLUDED)
    assert {h.requirement.scope_status for h in hits} == {ScopeStatus.EXCLUDED}
    assert hits[0].requirement.id == "EXC-001"
    requirement = hits[0].requirement
    assert hits[0].best_passage in {requirement.description, requirement.title, *requirement.acceptance_criteria}


def test_two_blueprints_do_not_share_a_tfidf_vocabulary(sample_blueprint, clinic_blueprint):
    shared = TfidfEmbedder()
    first = HybridRetriever(sample_blueprint, shared)
    before = first.score_all("monthly report CSV")[0].similarity
    HybridRetriever(clinic_blueprint, shared)
    assert first.score_all("monthly report CSV")[0].similarity == before


def test_bm25_prefers_matching_document_and_penalises_unknown_words():
    bm25 = BM25(["export monthly report", "reset password link"])
    plain = bm25.scores("export report")
    assert plain[0] > plain[1] == 0.0
    assert bm25.scores("export report blockchain")[0] < plain[0]


class CountingEmbedder:
    model_id = "counting"
    is_semantic = True

    def __init__(self):
        self.embedded = 0

    def fit(self, corpus):
        pass

    def embed(self, texts):
        self.embedded += len(texts)
        return np.ones((len(texts), 2), dtype=np.float32)


def test_requirement_vectors_are_cached_but_requests_are_not_written(tmp_path):
    first = CachedEmbedder(CountingEmbedder(), tmp_path)
    first.embed(["requirement one", "requirement two"], persist=True)
    first.embed(["a private client request"])
    second = CachedEmbedder(CountingEmbedder(), tmp_path)
    second.embed(["requirement one", "requirement two"], persist=True)
    assert (second.hits, second.inner.embedded) == (2, 0)
    second.embed(["a private client request"])
    assert second.inner.embedded == 1


def test_minilm_matches_meaning_not_spelling(minilm):
    a, b, c = minilm.embed(["download the report", "export the summary file", "reset my password"])
    assert a @ b > a @ c
    assert np.linalg.norm(a) == pytest.approx(1.0, abs=1e-5)
