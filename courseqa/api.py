"""FastAPI entry point for the CourseQA retrieval baseline."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from courseqa.corpus import load_chunks
from courseqa.grounding import (
    Excerpt, Proposer, Verifier, grounded_answer, no_proposal, no_verification,
)
from courseqa.retrieval import KeywordIndex

COURSE_NOTES = Path(__file__).resolve().parents[1] / "course_notes"
Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Query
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
    limit: int = Field(default=5, ge=1, le=20, strict=True)


class AnswerPart(BaseModel):
    question: str
    answer: str | None
    citations: list[str]
    refused: bool


class AnswerResponse(BaseModel):
    parts: list[AnswerPart]


def create_app(
    notes: Path = COURSE_NOTES, *,
    propose: Proposer = no_proposal,
    verify: Verifier = no_verification,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        chunks = load_chunks(notes)
        if not chunks:
            raise ValueError("Course notes directory contains no excerpts")
        app.state.index = KeywordIndex(chunks)
        yield

    app = FastAPI(title="CourseQA", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/search", response_model=SearchResponse)
    def search(search_request: SearchRequest, request: Request) -> SearchResponse:
        index: KeywordIndex = request.app.state.index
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
                for hit in index.search(search_request.query, limit=search_request.limit)
            ]
        )

    @app.post("/answer", response_model=AnswerResponse)
    def answer(payload: AnswerRequest, request: Request) -> AnswerResponse:
        parts = []
        for question in payload.questions:
            hits = search(SearchRequest(query=question, limit=payload.limit), request).hits
            excerpts = tuple(Excerpt(hit.chunk_id, hit.text) for hit in hits)
            result = grounded_answer(question, excerpts, propose, verify)
            parts.append(AnswerPart(
                question=question,
                answer=result.answer if result else None,
                citations=[result.chunk_id] if result else [],
                refused=result is None,
            ))
        return AnswerResponse(parts=parts)

    return app


app = create_app()
