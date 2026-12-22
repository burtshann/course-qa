import math

import pytest

from courseqa.corpus import Chunk
from courseqa.vector import VectorIndex, unit_vector


def test_cosine_ranks_and_preserves_source():
    chunks = (Chunk("a.md", None, 1, 2, "a"), Chunk("b.md", None, 3, 4, "b"))
    index = VectorIndex(chunks, [[0, 2], [3, 0]])
    hits = index.search([2, 0], limit=1)
    assert hits[0].chunk.chunk_id == "b.md:3-4"
    assert hits[0].score == pytest.approx(1)


@pytest.mark.parametrize("vector", [[], [0, 0], [math.nan], [math.inf]])
def test_invalid_vector(vector):
    with pytest.raises(ValueError):
        unit_vector(vector)


def test_dimension_mismatch():
    chunk = Chunk("a.md", None, 1, 1, "a")
    with pytest.raises(ValueError):
        VectorIndex((chunk,), [])
    index = VectorIndex((chunk,), [[1, 0]])
    with pytest.raises(ValueError):
        index.search([1])

def test_embedding_search_builds_once():
    from courseqa.vector import EmbeddingSearch

    class Provider:
        def __init__(self):
            self.calls = []

        def embed(self, texts):
            self.calls.append(texts)
            return [[1.0, 0.0] for _ in texts]

    provider = Provider()
    search = EmbeddingSearch((Chunk("a.md", None, 1, 1, "lesson"),), provider)
    assert search.search("first")[0].score == pytest.approx(1)
    search.search("second")
    assert provider.calls == [["lesson"], ["first"], ["second"]]
