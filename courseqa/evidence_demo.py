"""Start the optional Windows CPU evidence UI with python -m courseqa.evidence_demo."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import uvicorn
from fastapi import Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from courseqa.api import AnswerRequest, SearchHit
from courseqa.cpu_demo import build as original_app
from courseqa.evidence_reader import CheckedPart
from courseqa.evidence_scope import answer_for_demo
from courseqa.pipeline import RetrievalUnavailable
from courseqa.runtime import HOST, free_port, worker


class CheckedResponse(BaseModel):
    parts: list[CheckedPart]


def build(home, embed, chat):
    """The original UI, /answer and /search are still available for comparison."""
    app = original_app(home, embed, chat)

    @app.get("/evidence", response_class=HTMLResponse, include_in_schema=False)
    def page():
        return Path(__file__).with_name("evidence.html").read_text(encoding="utf-8")

    @app.post("/answer/evidence", response_model=CheckedResponse, response_model_exclude_unset=True)
    def checked(payload: AnswerRequest, request: Request):
        parts = []
        for question in payload.questions:
            try:
                hits = request.app.state.index.search(question, mode=payload.mode,
                                                      limit=payload.limit, for_answer=True)
            except RetrievalUnavailable:
                parts.append(CheckedPart(question=question, answer=None, citations=[], refused=True,
                                         reason="retrieval_error", candidates=[]))
                continue
            selected = {h.chunk.chunk_id:h.chunk for h in hits}
            result = answer_for_demo(question, selected, chat)
            result.candidates = [SearchHit(chunk_id=h.chunk.chunk_id, score=h.score, **vars(h.chunk))
                                 for h in hits]
            parts.append(result)
        return CheckedResponse(parts=parts)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", required=True, type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    home = args.home.resolve()
    stats = {}
    with ExitStack() as stack:
        embed = stack.enter_context(worker(home, "embed", stats))
        chat = stack.enter_context(worker(home, "chat", stats))
        app = build(home, embed, chat)
        port = args.port or free_port()
        print(f"CourseQA · evidence · http://{HOST}:{port}/evidence", flush=True)
        uvicorn.run(app, host=HOST, port=port, workers=1)


if __name__ == "__main__":
    main()
