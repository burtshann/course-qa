"""Rank source excerpts with a small in-memory BM25 index."""

import math
import re
from collections import Counter
from dataclasses import dataclass

from courseqa.corpus import Chunk

TOKEN = re.compile(r"[^\W_]+")
STOP_WORDS = frozenset(
    "a an and are as be can could did do does for from how i in is it of on or "
    "should the this to was were what when where which who why will with would you".split()
)


def tokenize(text: str) -> list[str]:
    return [token for token in TOKEN.findall(text.casefold()) if token not in STOP_WORDS]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class KeywordIndex:
    def __init__(self, chunks: tuple[Chunk, ...], tokenizer=tokenize) -> None:
        self.tokenizer = tokenizer
        self._chunks = chunks
        self._terms = tuple(Counter(tokenizer(chunk.text)) for chunk in chunks)
        lengths = tuple(terms.total() for terms in self._terms)
        average = (sum(lengths) / len(lengths) if lengths else 0) or 1
        frequencies = Counter(term for terms in self._terms for term in terms)
        self._idf = {
            term: math.log1p((len(chunks) - count + 0.5) / (count + 0.5))
            for term, count in frequencies.items()
        }
        self._normalizers = tuple(1.2 * (0.25 + 0.75 * length / average) for length in lengths)

    def search(self, query: str, *, limit: int = 5) -> list[Hit]:
        query_terms = sorted(set(self.tokenizer(query)) & self._idf.keys())
        if not query_terms or limit <= 0:
            return []

        hits = []
        for chunk, terms, normalizer in zip(self._chunks, self._terms, self._normalizers, strict=True):
            score = sum(
                self._idf[term] * terms[term] * 2.2 / (terms[term] + normalizer)
                for term in query_terms
                if terms[term]
            )
            if score > 0:
                hits.append(Hit(chunk, score))
        hits.sort(key=lambda hit: (-hit.score, hit.chunk.source, hit.chunk.start_line))
        return hits[:limit]
