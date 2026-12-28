"""Replay evidence-boundary fixtures at /search without an answer provider."""
import json
from collections import Counter
from pathlib import Path

from fastapi.testclient import TestClient

from courseqa.api import create_app
from evaluation.retrieval_demo import exact_source

here = Path(__file__).parent

def run():
    fixtures = json.loads((here / "evidence_boundary_cases.json").read_text())
    seen = {case["question"] for case in json.loads((here / "questions.json").read_text())}
    assert len({case["id"] for case in fixtures}) == len(fixtures)
    results = []
    with TestClient(create_app()) as client:
        for case in fixtures:
            assert (case["question"] in seen) == (case["set"] == "known_regression")
            gold = case["gold"]
            assert (gold is not None) == (case["expected"] == "answer")
            response = client.post("/search", json={"query":case["question"],"limit":5})
            response.raise_for_status()
            hits = response.json()["hits"]
            assert all(exact_source(hit) for hit in hits), case["id"]
            ranks = [rank for rank, hit in enumerate(hits, 1) if gold and
                     hit["source"] == gold[0] and hit["start_line"] <= gold[1] <= gold[2] <= hit["end_line"]]
            decision_if_any_hit = "answer" if hits else "abstain"
            results.append({"id":case["id"],"set":case["set"],"expected":case["expected"],
                            "hit_count":len(hits),"top_span":hits[0]["chunk_id"] if hits else None,
                            "gold_rank":next(iter(ranks),None),"decision_if_any_hit":decision_if_any_hit})
    return {
        "scope":"Fixed human labels; /search only. No answer generated, no model used.",
        "count":len(results),
        "false_allow_if_any_hit":sum(r["expected"]=="abstain" and r["hit_count"]>0 for r in results),
        "false_refusal_if_any_hit":sum(r["expected"]=="answer" and not r["hit_count"] for r in results),
        "supported_gold_top1":sum(r["gold_rank"]==1 for r in results),
        "supported_gold_top5":sum(r["gold_rank"] is not None for r in results),
        "by_set":dict(Counter(r["set"] for r in results)),
        "exact_excerpts_checked":sum(r["hit_count"] for r in results),
        "cases":results
    }

if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
