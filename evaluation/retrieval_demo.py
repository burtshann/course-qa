"""Score exact evidence retrieval, not answer generation, via the real /search route."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fastapi.testclient import TestClient

from courseqa.api import COURSE_NOTES, create_app

QUESTIONS = Path(__file__).with_name("questions.json")
BASE = "7053e6c0156d0b81aed2328f632e2ce809a2c533"


def source_lines(source: str) -> list[str]:
    raw_candidate = COURSE_NOTES / source
    candidate = raw_candidate.resolve()
    if not candidate.is_relative_to(COURSE_NOTES.resolve()) or not candidate.is_file():
        raise ValueError(f"Invalid note path: {source}")
    return candidate.read_text(encoding="utf-8-sig").splitlines()


def load_cases(path: Path = QUESTIONS) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if len(cases) != 30 or len({c["id"] for c in cases}) != 30:
        raise ValueError("Expected 30 unique question IDs")
    if sum(c["category"] == "out_of_scope" for c in cases) != 10:
        raise ValueError("Expected 10 out-of-scope cases")
    for case in cases:
        gold = case["evidence"]
        if case["category"] == "out_of_scope":
            if gold is not None or case["expected_answer"] is not None:
                raise ValueError(f"Out-of-scope case cannot have evidence or answer: {case['id']}")
        elif case["category"] not in {"direct", "paraphrase"} or not gold or not case["expected_answer"]:
            raise ValueError(f"Supported case must have valid evidence and answer: {case['id']}")
        elif not 1 <= gold["start_line"] <= gold["end_line"] <= len(source_lines(gold["source"])):
            raise ValueError(f"Reference span outside course notes: {case['id']}")
    return cases


def exact_source(hit: dict) -> bool:
    lines = source_lines(hit["source"])
    lo, hi = hit["start_line"], hit["end_line"]
    return 1 <= lo <= hi <= len(lines) and hit["text"] == "\n".join(lines[lo-1:hi])


def covers(hit: dict, gold: dict) -> bool:
    return hit["source"] == gold["source"] and hit["start_line"] <= gold["start_line"] <= gold["end_line"] <= hit["end_line"]


def run() -> dict:
    records = []
    with TestClient(create_app()) as client:
        health = client.get("/health")
        health.raise_for_status()
        if health.json() != {"status": "ok"}:
            raise RuntimeError("Health endpoint returned an unexpected result")
        for case in load_cases():
            response = client.post("/search", json={"query": case["question"], "limit": 5})
            response.raise_for_status()
            hits = response.json()["hits"]
            for hit in hits:
                if not exact_source(hit):
                    raise ValueError(f"Source excerpt mismatch for {case['id']}: {hit['chunk_id']}")
            gold = case["evidence"]
            rank = next((i for i, h in enumerate(hits, 1) if gold and covers(h, gold)), None)
            records.append({
                "id": case["id"], "category": case["category"], "question": case["question"],
                "evidence_rank_top5": rank, "hit_count": len(hits),
                "returned_spans": [h["chunk_id"] for h in hits],
                "top_excerpt_preview": hits[0]["text"].partition("\n\n")[2].split("\n")[0][:320] if hits else None,
            })
    supported = [r for r in records if r["category"] != "out_of_scope"]
    outside = [r for r in records if r["category"] == "out_of_scope"]
    return {
        "source_commit": BASE,
        "evaluation_scope": "local BM25 retrieval with /search; no model, no answer evaluation",
        "question_count": len(records), "supported_count": len(supported), "out_of_scope_count": len(outside),
        "supported_exact_evidence_hits": {
            f"top_{k}": sum(r["evidence_rank_top5"] is not None and r["evidence_rank_top5"] <= k for r in supported)
            for k in (1, 3, 5)
        },
        "out_of_scope_with_any_hit": sum(r["hit_count"] > 0 for r in outside),
        "returned_excerpt_count": sum(r["hit_count"] for r in records),
        "returned_excerpts_matching_source": sum(r["hit_count"] for r in records),
        "records": records,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", type=Path, help="Write full benchmark results to this file.")
    args = p.parse_args()
    result = run()
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("CourseQA: local retrieval benchmark (no language model)")
    print("Supported exact evidence:", result["supported_exact_evidence_hits"], "of", result["supported_count"])
    print("Out-of-scope questions with a lexical hit:", result["out_of_scope_with_any_hit"], "of", result["out_of_scope_count"])
    print("Returned excerpts exact:", result["returned_excerpts_matching_source"], "of", result["returned_excerpt_count"])
    for id in ("Q17", "Q22", "Q24"):
        r = next(r for r in result["records"] if r["id"] == id)
        print(f"\n{id}: {r['question']}")
        print("Gold evidence rank:", r["evidence_rank_top5"], "| top result:", r["returned_spans"][0] if r["returned_spans"] else "(no hit)")
        if r["top_excerpt_preview"]:
            print(r["top_excerpt_preview"])


if __name__ == "__main__":
    main()
