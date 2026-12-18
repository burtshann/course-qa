# CourseQA local evidence-gate prototype

Based on PR #2 head 7053e6c0156d0b81aed2328f632e2ce809a2c533,
base 83f39b40b14705826077cdd94f7bb15e387384e1. This supersedes the first
isolated /answer trial; no GitHub commit was created.

Search is unchanged. POST /answer with {"questions":["...","..."]} processes
each already-separated question on its own. For each, retrieval is independent.
The proposed extract must be an exact substring of the cited retrieved chunk,
and an injected verifier must explicitly confirm relevance. Without a configured
proposer and verifier the API refuses. It does not split a compound sentence,
infer relevance on its own, or call any model. The test verifier is deliberately
keyed to fixed gold labels: these results are contract tests, not answer accuracy.

Run from this directory:
  python -m unittest discover -s tests -p test_grounding_boundary.py -v
  python -m evaluation.retrieval_demo
  python -m evaluation.evidence_boundary_replay

Observed locally: 7 unittest methods passed including six fixture subtests.
Two-question mixed request returned the supported extract and refused the other
part. Original 30-case retrieval benchmark: 20/20 supported top-1, 9/10 unsupported
with a lexical hit, 124/124 excerpts matching source. Runtime used Python 3.12,
FastAPI 0.141.1, Pydantic 2.13.4, httpx 0.28.1, not the pinned environment.
Pytest, remote CI, independent review and prospective semantic testing remain
unverified. No external model calls, push or deployment.

## 02:00 follow-up
Ten unittest methods pass after adding part-isolated runtime failure, malformed
draft, and single compound-question regression coverage. Unavailable adapters
(refusing on caught ValueError, OSError including timeout, and RuntimeError)
log only exception type. Single compound question remains atomic; if the verifier
does not support it as a whole it is refused, not automatically split. No model
provider or semantic validation, full pytest, or GitHub write occurred.
