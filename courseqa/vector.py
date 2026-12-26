"""Embedding retrieval with an explicit provider and cosine similarity."""
import json
import math
from dataclasses import dataclass, field
from typing import Protocol
from urllib.request import Request, urlopen

from courseqa.corpus import Chunk
from courseqa.retrieval import Hit


class Embeddings(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class OpenAIEmbeddings:
    api_key: str = field(repr=False)
    model: str = "text-embedding-3-small"
    timeout: float = 30

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        request = Request(
            "https://api.openai.com/v1/embeddings",
            data=json.dumps({"model": self.model, "input": texts}).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        with urlopen(request, timeout=self.timeout) as response:
            data = json.load(response)["data"]
        if len(data) != len(texts) or sorted(row["index"] for row in data) != list(range(len(texts))):
            raise ValueError("Invalid embedding response indices")
        return [row["embedding"] for row in sorted(data, key=lambda row: row["index"])]


def unit_vector(values: list[float]) -> tuple[float, ...]:
    if not values or not all(type(x) in (float, int) and math.isfinite(x) for x in values):
        raise ValueError("Embedding must contain finite numbers")
    norm = math.hypot(*values)
    if not norm or not math.isfinite(norm):
        raise ValueError("Embedding must have finite nonzero length")
    return tuple(x / norm for x in values)


class VectorIndex:
    def __init__(self, chunks: tuple[Chunk, ...], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("One embedding is required per chunk")
        self.chunks = chunks
        self.vectors = tuple(unit_vector(vector) for vector in vectors)
        if len({len(vector) for vector in self.vectors}) > 1:
            raise ValueError("Embedding dimensions must agree")

    def search(self, vector: list[float], *, limit: int = 5) -> list[Hit]:
        query = unit_vector(vector)
        if self.vectors and len(query) != len(self.vectors[0]):
            raise ValueError("Query dimension differs from index")
        hits = [
            Hit(chunk, sum(a * b for a, b in zip(query, stored, strict=True)))
            for chunk, stored in zip(self.chunks, self.vectors, strict=True)
        ]
        positive = (hit for hit in hits if hit.score > 0)
        return sorted(positive, key=lambda hit: (
            -hit.score, hit.chunk.source, hit.chunk.start_line
        ))[:max(0, limit)]


class EmbeddingSearch:
    """Build an in-memory index once per process on first use."""

    def __init__(self, chunks: tuple[Chunk, ...], provider: Embeddings) -> None:
        from threading import Lock

        self.chunks = chunks
        self.provider = provider
        self._index: VectorIndex | None = None
        self._lock = Lock()

    def search(self, query: str, *, limit: int = 5) -> list[Hit]:
        with self._lock:
            if self._index is None:
                builder = getattr(self.provider, "build_index", None)
                self._index = (builder(self.chunks) if builder else
                               VectorIndex(self.chunks, self.provider.embed([c.text for c in self.chunks])))
            index = self._index
        vectors = self.provider.embed([query])
        if len(vectors) != 1:
            raise ValueError("Expected one query embedding")
        return index.search(vectors[0], limit=limit)
