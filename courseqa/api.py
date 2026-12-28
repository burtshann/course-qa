"""Source-preserving retrieval and independent extractive answers."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from courseqa import __version__
from courseqa.corpus import load_chunks
from courseqa.retrieval import tokenize
from courseqa.grounding import (
    Excerpt, Proposer, Verifier, grounded_answer, no_proposal, no_verification,
)
from courseqa.pipeline import Mode, RetrievalConfig, RetrievalUnavailable, Retriever
from courseqa.vector import Embeddings

COURSE_NOTES = Path(__file__).resolve().parents[1] / "course_notes"
Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Query
    mode: Mode | None = None
    limit: int = Field(default=5, ge=1, le=20, strict=True)


class SearchHit(BaseModel):
    chunk_id: str
    source: str
    heading: str | None
    start_line: int
    end_line: int
    text: str
    score: float


class SearchResponse(BaseModel):
    hits: list[SearchHit]


class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions: list[Query] = Field(min_length=1, max_length=4)
    mode: Mode | None = None
    limit: int = Field(default=5, ge=1, le=20, strict=True)


class Evidence(BaseModel):
    source: str
    heading: str | None
    start_line: int
    end_line: int
    quote: str


class AnswerPart(BaseModel):
    question: str
    answer: str | None
    citations: list[str]
    refused: bool
    evidence: Evidence | None = None
    explanation: str | None = None
    candidates: list[SearchHit] | None = None
    reason: str | None = None


class AnswerResponse(BaseModel):
    parts: list[AnswerPart]


def answer_part(question, chunks, propose, verify, reader=None) -> AnswerPart:
    excerpts = tuple(Excerpt(key, chunk.text) for key, chunk in chunks.items())
    result = grounded_answer(question, excerpts, propose, verify)
    if result is None:
        part = AnswerPart(question=question, answer=None, citations=[], refused=True)
        if reader is not None:
            part.reason = ("model_error" if any("error" in c for c in reader.calls)
                           else "insufficient" if chunks else "no_hits")
        return part
    chunk = chunks[result.chunk_id]
    offset = chunk.text.index(result.answer)
    start = chunk.start_line + chunk.text.count("\n", 0, offset)
    evidence = Evidence(source=chunk.source, heading=chunk.heading, start_line=start,
                        end_line=start + result.answer.count("\n"), quote=result.answer)
    part = AnswerPart(question=question, answer=result.answer,
                      citations=[result.chunk_id], refused=False, evidence=evidence)
    if reader is not None:
        part.explanation = reader.explanation
    return part


def create_app(
    notes: Path = COURSE_NOTES, *,
    propose: Proposer = no_proposal,
    verify: Verifier = no_verification,
    embeddings: Embeddings | None = None,
    config: RetrievalConfig = RetrievalConfig(),
    tokenizer=tokenize, reader_factory=None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        chunks = load_chunks(notes)
        if not chunks:
            raise ValueError("Course notes directory contains no excerpts")
        app.state.index = Retriever(chunks, embeddings, config, tokenizer)
        yield

    app = FastAPI(title="CourseQA", version=__version__, lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/search", response_model=SearchResponse)
    def search(search_request: SearchRequest, request: Request) -> SearchResponse:
        index: Retriever = request.app.state.index
        try:
            hits = index.search(search_request.query, mode=search_request.mode,
                                limit=search_request.limit)
        except RetrievalUnavailable:
            raise HTTPException(503, "Retrieval unavailable") from None
        return SearchResponse(
            hits=[
                SearchHit(
                    chunk_id=hit.chunk.chunk_id,
                    source=hit.chunk.source,
                    heading=hit.chunk.heading,
                    start_line=hit.chunk.start_line,
                    end_line=hit.chunk.end_line,
                    text=hit.chunk.text,
                    score=hit.score,
                )
                for hit in hits
            ]
        )

    @app.post("/answer", response_model=AnswerResponse, response_model_exclude_unset=True)
    def answer(payload: AnswerRequest, request: Request) -> AnswerResponse:
        index: Retriever = request.app.state.index
        parts = []
        for question in payload.questions:
            retrieval_failed = False
            try:
                hits = index.search(question, mode=payload.mode, limit=payload.limit,
                                    for_answer=True)
            except RetrievalUnavailable:
                hits = []
                retrieval_failed = True
            chunks = {hit.chunk.chunk_id: hit.chunk for hit in hits}
            if reader_factory is not None:
                reader = reader_factory()
                part = answer_part(question, chunks, reader.propose, reader.verify, reader)
                if retrieval_failed:
                    part.reason = "retrieval_error"
                part.candidates = [SearchHit(chunk_id=h.chunk.chunk_id, score=h.score,
                                             **vars(h.chunk)) for h in hits]
                parts.append(part)
            else:
                parts.append(answer_part(question, chunks, propose, verify))
        return AnswerResponse(parts=parts)

    return app


app = create_app()
