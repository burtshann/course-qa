"""Offline regression suite for the integrated retrieval and answer boundary."""
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from courseqa import mock, vector
from courseqa.api import COURSE_NOTES, create_app
from courseqa.corpus import Chunk
from courseqa.demo import app
from courseqa.grounding import Proposal
from courseqa.pipeline import RetrievalConfig, Retriever, fuse
from courseqa.retrieval import Hit
from courseqa.vector import VectorIndex
from evaluation.compare import MODES, run

A = Chunk("a.md", "A", 1, 1, "amber")
B = Chunk("b.md", "B", 1, 1, "blue")
C = Chunk("c.md", "C", 1, 1, "cyan")
SUPPORTED = "Why can a default list preserve mutations across function calls?"
CHINESE = "读取失败时，上下文管理器还会关闭文件吗？"
OUTSIDE = "In Python, can await appear outside an async function?"


@pytest.fixture(autouse=True)
def no_paid_calls(monkeypatch):
    monkeypatch.setattr(vector, "urlopen", lambda *a, **kw: pytest.fail("network attempted"))


def test_original_all_negative_diagnostic():
    index = VectorIndex((A, B), [[-1, 0], [-1, 1]])
    assert index.search([1, 0]) == []
    assert VectorIndex((C,), [[0, 1]]).search([1, 0]) == []


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
@pytest.mark.parametrize("direction", [[-1, 0], [0, 1], [0.1, 1]])
def test_negative_zero_and_weak_hits_never_reach_proposer(mode, direction):
    class Weak:
        def embed(self, texts):
            return [[1, 0] for _ in texts] if len(texts) > 1 else [direction]
    propose = Mock()
    with TestClient(create_app(embeddings=Weak(), propose=propose)) as client:
        q = "quasars"
        assert client.post("/search", json={"query": q, "mode": mode}).json()["hits"] == []
        part, = client.post("/answer", json={"questions": [q], "mode": mode}).json()["parts"]
        assert part["refused"] and not part["citations"] and part["answer"] is None
    propose.assert_not_called()


def test_weak_keyword_gate_keeps_diagnostic_search():
    p = Mock()
    with TestClient(create_app(config=RetrievalConfig(min_bm25=999), propose=p)) as client:
        assert client.post("/search", json={"query": SUPPORTED}).json()["hits"]
        assert client.post("/answer", json={"questions": [SUPPORTED]}).json()["parts"][0]["refused"]
    p.assert_not_called()


def test_fusion_uses_rank_and_deduplicates_before_limiting():
    words = [Hit(A, 5000), Hit(B, 3)]
    dense = [Hit(C, 0.9), Hit(B, 0.4)]
    fused = fuse(words, dense, RetrievalConfig())
    assert [h.chunk for h in fused] == [B, A, C]
    assert fused[0].score == pytest.approx(1 / 62)
    assert fuse(words, dense, RetrievalConfig(vector_weight=0.999))[0].chunk == C


def test_hybrid_unions_distinct_hits_and_uses_threshold_before_fusion():
    class Fixed:
        def embed(self, texts):
            return [[0, 1], [1, 0], [0.05, 1]] if len(texts) > 1 else [[1, 0]]
    index = Retriever((A, B, C), Fixed(), RetrievalConfig(min_bm25=0, vector_weight=0.7))
    def order(mode, limit=3):
        return [h.chunk for h in index.search("amber", mode=mode, limit=limit)]
    assert order("keyword") == [A]
    assert order("vector") == [B]
    assert order("hybrid") == [B, A]
    assert order("hybrid", 1) == [B]


@pytest.mark.parametrize("kwargs", [
    {"min_cosine": 0}, {"min_cosine": float("nan")}, {"min_cosine": 1.1},
    {"min_bm25": -1}, {"vector_weight": 1}, {"rrf_k": 0}, {"mode": "typo"},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        RetrievalConfig(**kwargs)


def test_no_implicit_provider_and_invalid_mode(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    with TestClient(create_app()) as client:
        assert client.post("/search", json={"query": SUPPORTED, "mode": "vector"}).status_code == 503
        assert client.post("/answer", json={"questions": [SUPPORTED], "mode": "hybrid"}).json()["parts"][0]["refused"]
        assert client.post("/answer", json={"questions": [SUPPORTED], "mode": "typo"}).status_code == 422
        assert client.post("/search", json={"query": SUPPORTED, "mode": "typo"}).status_code == 422


@pytest.mark.parametrize("mode", MODES)
def test_mixed_questions_quotes_and_provenance(mode):
    with TestClient(app) as client:
        questions = [SUPPORTED, OUTSIDE, "Kubernetes Terraform Raft", "Which construct closes a file automatically even if reading fails?"]
        parts = client.post("/answer", json={"questions": questions, "mode": mode}).json()["parts"]
    assert [p["question"] for p in parts] == questions
    assert [p["refused"] for p in parts] == [False, True, True, False]
    for part, line in ((parts[0], 9), (parts[-1], 23)):
        evidence = part["evidence"]
        assert evidence["source"] == "04-functions.md"
        assert evidence["start_line"] == evidence["end_line"] == line
        original = (COURSE_NOTES / evidence["source"]).read_text(encoding="utf-8").splitlines()
        assert original[line-1] == part["answer"] == evidence["quote"]
        assert len(part["citations"]) == 1
    for part in parts[1:3]:
        assert "evidence" not in part and not part["citations"] and part["answer"] is None


def test_cross_language_and_default_mode():
    with TestClient(app) as client:
        for mode, expected in (("keyword", True), ("vector", False), ("hybrid", False), (None, False)):
            body = {"questions": [CHINESE]}
            if mode:
                body["mode"] = mode
            part, = client.post("/answer", json=body).json()["parts"]
            assert part["refused"] is expected
            if not expected:
                assert part["evidence"]["start_line"] == 23


@pytest.mark.parametrize("stage", ["build", "query", "shape", "proposal", "verifier"])
def test_model_fault_stays_local_and_redacted(stage, caplog):
    class AdapterError(Exception):
        pass

    class Faulty(mock.MockEmbeddings):
        failed = False
        def embed(self, texts):
            if stage == "build" and not self.failed:
                self.failed = True
                raise TimeoutError("private failure")
            if texts == [SUPPORTED]:
                if stage == "query":
                    raise AdapterError("private failure")
                if stage == "shape":
                    return [[1]]
            return super().embed(texts)

    def wrapper(fn, name):
        def call(question, *args):
            if name == stage and question == SUPPORTED:
                raise AdapterError("private failure")
            return fn(question, *args)
        return call

    api = create_app(embeddings=Faulty(), propose=wrapper(mock.propose, "proposal"),
                     verify=wrapper(mock.verify, "verifier"))
    with TestClient(api) as client:
        response = client.post("/answer", json={"mode": "hybrid", "questions": [SUPPORTED, CHINESE]})
        assert response.status_code == 200
        assert [p["refused"] for p in response.json()["parts"]] == [True, False]
        assert "private failure" not in response.text + caplog.text
        if stage == "query":
            err = client.post("/search", json={"mode": "vector", "query": SUPPORTED})
            assert err.status_code == 503 and "private failure" not in err.text


def test_even_perfect_similarity_does_not_authorize_a_real_but_irrelevant_quote():
    class Identical:
        def embed(self, texts):
            return [[1] for _ in texts]
    def draft(q, docs):
        return Proposal(docs[0].text, docs[0].chunk_id)
    verify = Mock(return_value=False)
    with TestClient(create_app(embeddings=Identical(), propose=draft, verify=verify)) as client:
        part, = client.post("/answer", json={"questions": [OUTSIDE], "mode": "vector"}).json()["parts"]
    assert part["refused"]
    verify.assert_called_once()


def test_partial_and_unrelated_compound_request_refuses():
    with TestClient(app) as client:
        q = "Does a context manager close a file when reading fails, and can __aexit__ suppress an exception?"
        assert client.post("/answer", json={"questions": [q]}).json()["parts"][0]["refused"]


def test_multiline_quote_and_untrusted_proposal(tmp_path):
    (tmp_path / "notes.md").write_text("# Original\n\nalpha\nbeta\n", encoding="utf-8")
    def propose(q, excerpts):
        return Proposal("alpha\nbeta" if q == "alpha" else "alpha fake", excerpts[0].chunk_id)
    with TestClient(create_app(tmp_path, propose=propose, verify=lambda *a: True,
                               config=RetrievalConfig(min_bm25=0))) as client:
        a, b = client.post("/answer", json={"questions": ["alpha", "beta"]}).json()["parts"]
    assert (a["evidence"]["start_line"], a["evidence"]["end_line"]) == (3, 4)
    assert b["refused"]


def test_three_mode_replay_and_home():
    with TestClient(app) as client:
        assert "三路对照" in client.get("/").text
    report = run()
    for mode in MODES:
        stats = report["summary"][mode]
        assert stats["top5"] == 20
        assert stats["unsupported_refused"] == 10
        assert stats["supported_answered"] >= 15
        for probe in report["separate_boundary_probes"][mode]:
            assert probe["observed"] == probe["expected"]


@pytest.mark.parametrize("question", [
    "Does a context manager close the file if reading fails before another_stream.read returns?",
    "Can I use a sentinel default for a new list when a distributed transaction fails?",
    "How do I make a new list on each call? What is a semaphore?",
])
def test_unverified_example_or_extra_topic_is_refused(question):
    with TestClient(app) as client:
        part, = client.post("/answer", json={"questions": [question]}).json()["parts"]
    assert part["refused"] and not part["citations"]
