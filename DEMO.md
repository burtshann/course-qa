# CourseQA | Reproducible retrieval demo

A private local build based on PR #2 head `7053e6c0156d0b81aed2328f632e2ce809a2c533`. The original four course files, /search API and keyword index are unchanged. This package adds a 30-question benchmark, reference answers and exact line anchors, tests, and a demonstration script.

## Run in about three minutes (after installing packages)

Unzip, open a terminal in the extracted project folder, then run:

```shell
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m evaluation.retrieval_demo --json evaluation/my-results.json
.\.venv\Scripts\python.exe -m uvicorn courseqa.api:app
```

macOS/Linux:

```shell
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m evaluation.retrieval_demo --json evaluation/my-results.json
.venv/bin/python -m uvicorn courseqa.api:app
```

The packages are the same pins as the original project. This run used Python 3.12.16 on Linux; Windows was not tested here. Installation needs access to your Python package index; the demo itself uses no network or API key.

Open <http://127.0.0.1:8000/docs> and expand **POST /search**. Use **Try it out** and compare:

| Scenario | Request JSON | What to point out |
|---|---|---|
| Citable evidence | `{"query":"Why can a default list preserve mutations across function calls?","limit":1}` | `04-functions.md:7-18`; line 9 supports the answer. |
| No match | `{"query":"Kubernetes ingress controller configuration?","limit":1}` | Search returns `hits: []`. An answer stage should abstain; this search endpoint does not generate an answer or refusal. |
| The important failure | `{"query":"In Python, can await appear outside an async function?","limit":1}` | Still returns the mutable-default paragraph. The citation is real, but irrelevant. Word overlap alone does not justify answering. |

**Interview prompt:** “I reproduced a case where keyword search returned a real source span that did not answer the question. The next development gate is grading whether each citation supports the generated claim and testing refusals on out-of-course questions.”

## Recorded result and scoring rules

- Original tests: **17/17 passed**. Combined tests: **21/21 passed**, with one existing Starlette TestClient deprecation warning.
- Supported cases: **20/20** at each of rank 1, top 3, top 5. A retrieval success requires one returned excerpt from the exact file covering the entire reference interval, not word or file overlap.
- **124/124** returned excerpts exactly matched the source lines. This is text provenance, **not** semantic relevance.
- **9/10** out-of-scope questions still returned at least one hit. This is a lexical retrieval finding, **not** a measurement of model hallucination or refusal rate.

`evaluation/questions.json` contains 20 supported questions (including paraphrases) and 10 that are out-of-scope relative to the four notes. `evaluation/verified-results.json` is an actual run through the FastAPI request contract; it lists the returned chunk IDs and gold evidence ranks for every question. The gold reference answers are for later answer-stage judging, not used by retrieval. This is a small developer-authored fixture, not a held-out validation set or a claim of production-level accuracy.

**Not in this build:** embeddings, an external language model, production /answer, or the head-to-head RAG/non-RAG answer-quality comparison. The prior isolated mock-answer trial is separate and was not silently merged into this build. No GitHub write, cloud CI run or deployment was performed.
