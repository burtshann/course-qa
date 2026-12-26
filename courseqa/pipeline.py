"""Retrieval policies. A rank is never a verdict on answerability."""
from dataclasses import dataclass
from math import isfinite
from typing import Literal

from courseqa.corpus import Chunk
from courseqa.retrieval import Hit, KeywordIndex, tokenize
from courseqa.vector import Embeddings, EmbeddingSearch

Mode = Literal["keyword", "vector", "hybrid"]


@dataclass(frozen=True)
class RetrievalConfig:
    mode: Mode = "keyword"
    min_cosine: float = 0.30
    min_bm25: float = 1.0
    vector_weight: float = 0.5
    rrf_k: int = 60

    def __post_init__(self):
        if self.mode not in ("keyword", "vector", "hybrid"):
            raise ValueError("Unknown mode")
        if not 0 < self.min_cosine <= 1:
            raise ValueError("min_cosine must be in (0, 1]")
        if not isfinite(self.min_bm25) or self.min_bm25 < 0:
            raise ValueError("min_bm25 must be finite and nonnegative")
        if not 0 < self.vector_weight < 1 or type(self.rrf_k) is not int or self.rrf_k < 1:
            raise ValueError("Invalid fusion parameters")


def fuse(keyword: list[Hit], vector: list[Hit], cfg: RetrievalConfig) -> list[Hit]:
    """Weighted reciprocal rank fusion over already filtered lists."""
    scores: dict[str, float] = {}
    chunks = {}
    for ranking, weight in ((keyword, 1 - cfg.vector_weight), (vector, cfg.vector_weight)):
        for rank, hit in enumerate(ranking, 1):
            key = hit.chunk.chunk_id
            chunks[key] = hit.chunk
            scores[key] = scores.get(key, 0.0) + weight / (cfg.rrf_k + rank)
    ranked = [Hit(chunks[key], score) for key, score in scores.items()]
    return sorted(ranked, key=lambda h: (-h.score, h.chunk.source, h.chunk.start_line))


class RetrievalUnavailable(RuntimeError):
    pass


class Retriever:
    def __init__(self, chunks: tuple[Chunk, ...], provider: Embeddings | None,
                 config: RetrievalConfig, tokenizer=tokenize):
        self.config = config
        self.size = len(chunks)
        self.keyword = KeywordIndex(chunks, tokenizer)
        self.vector = EmbeddingSearch(chunks, provider) if provider is not None else None

    def search(self, query: str, *, mode: Mode | None, limit: int,
               for_answer: bool = False) -> list[Hit]:
        selected = mode or self.config.mode
        if limit <= 0:
            return []
        vector: list[Hit] = []
        if selected != "keyword":
            if self.vector is None:
                raise RetrievalUnavailable("No embedding provider configured")
            try:
                raw = self.vector.search(query, limit=self.size)
            except Exception as exc:
                raise RetrievalUnavailable("Embedding failure") from exc
            vector = [h for h in raw if h.score >= self.config.min_cosine]
            if selected == "vector":
                return vector[:limit]

        keyword = self.keyword.search(query, limit=self.size)
        # Keep the original diagnostic /search contract for keyword hits.
        if for_answer or selected == "hybrid":
            keyword = [h for h in keyword if h.score >= self.config.min_bm25]
        if selected == "keyword":
            return keyword[:limit]
        return fuse(keyword, vector, self.config)[:limit]
