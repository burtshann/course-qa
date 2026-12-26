"""Repeatable, offline comparison. Record retrieval, abstention and source checks separately."""
import argparse
import json
from pathlib import Path

from fastapi.testclient import TestClient

from courseqa.demo import app
from evaluation.retrieval_demo import covers, exact_source, load_cases, source_lines

MODES = ("keyword", "vector", "hybrid")


def evaluate(client, case, mode):
    question = case["question"]
    search = client.post("/search", json={"mode": mode, "query": question})
    search.raise_for_status()
    hits = search.json()["hits"]
    if not all(map(exact_source, hits)):
        raise ValueError("Source mismatch")
    gold = case["evidence"]
    rank = next((i for i, h in enumerate(hits, 1) if gold and covers(h, gold)), None)
    r = client.post("/answer", json={"mode": mode, "questions": [question]})
    r.raise_for_status()
    part, = r.json()["parts"]
    if part["refused"]:
        assert not part["citations"] and part["answer"] is None and not part.get("evidence")
    else:
        evidence = part["evidence"]
        cited, = part["citations"]
        chunk = next(h for h in hits if h["chunk_id"] == cited)
        assert covers(chunk, evidence)
        lines = source_lines(evidence["source"])
        span = "\n".join(lines[evidence["start_line"] - 1:evidence["end_line"]])
        assert span == evidence["quote"] == part["answer"]
    return dict(id=case["id"], supported=bool(gold), rank=rank,
                hits=[h["chunk_id"] for h in hits], part=part)


def summarize(rows):
    positives = [r for r in rows if r["supported"]]
    negatives = [r for r in rows if not r["supported"]]
    return {
        "supported": len(positives),
        "top1": sum(r["rank"] == 1 for r in positives),
        "top5": sum(r["rank"] is not None for r in positives),
        "supported_answered": sum(not r["part"]["refused"] for r in positives),
        "unsupported": len(negatives),
        "unsupported_with_hits": sum(bool(r["hits"]) for r in negatives),
        "unsupported_refused": sum(r["part"]["refused"] for r in negatives),
        "exact_quotes_checked": sum(not r["part"]["refused"] for r in rows),
        "exact_chunks_checked": sum(len(r["hits"]) for r in rows),
    }


def run():
    cases = load_cases()
    probes = json.loads(Path(__file__).with_name("evidence_boundary_cases.json")
                        .read_text(encoding="utf-8"))
    result = {"scope": "Offline simulated models, 30 fixed cases. No semantic grading.",
              "summary": {}, "records": {}, "separate_boundary_probes": {}}
    with TestClient(app) as client:
        for mode in MODES:
            rows = [evaluate(client, case, mode) for case in cases]
            result["records"][mode] = rows
            result["summary"][mode] = summarize(rows)
            checks = []
            for probe in probes:
                r = client.post("/answer", json={"mode": mode, "questions": [probe["question"]]})
                r.raise_for_status()
                part, = r.json()["parts"]
                checks.append({"id": probe["id"], "expected": probe["expected"],
                               "observed": "abstain" if part["refused"] else "answer",
                               "citations": part["citations"]})
            result["separate_boundary_probes"][mode] = checks
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    result = run()
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
