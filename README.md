# CourseQA

CourseQA is a portfolio project for answering questions about original Python course notes. The project uses Python 3.11, FastAPI and Pydantic to implement retrieval-augmented generation (RAG) directly.

The retrieval baseline searches four lessons with BM25 and returns matching excerpts with their Markdown filenames and line ranges. It runs locally without model credentials.

## Run the search API

```bash
python -m pip install -r requirements-dev.txt
python -m uvicorn courseqa.api:app
```

Open the [interactive API docs](http://127.0.0.1:8000/docs) and try `POST /search` with this JSON body.

```json
{"query": "mutable default arguments", "limit": 1}
```

The `hits` array contains each excerpt's identifier, source path relative to `course_notes/`, heading, inclusive line numbers, text and score. Queries with no matching terms return an empty array. Use `GET /health` to check startup and run `python -m pytest` to verify the baseline.

## Roadmap

1. Index the same chunks with embeddings and evaluate keyword, vector and combined retrieval.
2. Add LLM answer generation with validated citations and refusal when the notes provide insufficient evidence.
3. Run the 30-question RAG and non-RAG comparison with recorded model responses, then write the three-minute demo.

See [Collaboration and setup](docs/collaboration.md) for the review process and development record.
