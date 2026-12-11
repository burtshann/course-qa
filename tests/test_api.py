import pytest
from fastapi.testclient import TestClient

from courseqa.api import COURSE_NOTES, app


def test_the_api_returns_citable_excerpts() -> None:
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        response = client.post("/search", json={"query": "mutable default arguments", "limit": 1})
    assert response.status_code == 200
    hit, = response.json()["hits"]
    assert hit["heading"] == "Default arguments and mutable values"
    assert hit["source"] == "04-functions.md"
    assert hit["chunk_id"] == f'{hit["source"]}:{hit["start_line"]}-{hit["end_line"]}'
    lines = (COURSE_NOTES / hit["source"]).read_text(encoding="utf-8").splitlines()
    assert hit["text"] == "\n".join(lines[hit["start_line"] - 1:hit["end_line"]])


def test_the_api_returns_no_hits_without_evidence() -> None:
    with TestClient(app) as client:
        response = client.post("/search", json={"query": "What is photosynthesis?"})
    assert response.status_code == 200
    assert response.json() == {"hits": []}


@pytest.mark.parametrize("payload", [
    {}, {"query": "   "}, {"query": "test", "limit": 0},
    {"query": "test", "limit": 21}, {"query": "test", "limit": "2"},
    {"query": "test", "other": True}, {"query": "x" * 1001},
])
def test_the_api_rejects_invalid_input(payload: dict) -> None:
    with TestClient(app) as client:
        response = client.post("/search", json=payload)
    assert response.status_code == 422
