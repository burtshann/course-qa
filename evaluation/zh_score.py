"""Verify gold coverage, quotes and timings. Content grades require output-specific review."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from courseqa.api import COURSE_NOTES
from courseqa.corpus import load_chunks
from courseqa.coverage import complete
from courseqa.runtime import digest
from evaluation.zh_run import CASES, MODES, save, read


def timings(items):
    v = sorted(items)
    return {"n":len(v),"p50":round(statistics.median(v),3),
            "p95":round(v[math.ceil(len(v)*.95)-1],3),"max":round(max(v),3)} if v else {}


def score(out):
    answers = out/"answers.jsonl"
    original = read(out/"retrieval.json")
    generation = read(out/"generation.json")
    assert generation["retrieval_sha256"] == digest(out/"retrieval.json")
    assert original["stats"]["cases_sha256"] == digest(CASES)
    cases = {c["id"]:c for c in read(CASES)}
    rows = [json.loads(line) for line in answers.read_text(encoding="utf8").splitlines()]
    chunks = {c.chunk_id:c for c in load_chunks(COURSE_NOTES)}
    from courseqa.local_vectors import identity, fingerprint
    from courseqa.runtime import MODELS
    assert original["stats"]["cache"]["key"] == fingerprint(identity(chunks.values(), MODELS["embed"]))
    assert len(rows) == 120 and {(r["id"],r["mode"]) for r in rows} == {
        (q,m) for q in cases for m in MODES}
    reviewed = {}
    if (out/"review.json").exists():
        review = read(out/"review.json")
        if review["answers_sha256"] == digest(answers):
            reviewed = review["grades"]
    if reviewed:
        assert set(reviewed) == {r["id"]+"/"+r["mode"] for r in rows if not r["part"]["refused"]}
    details = []
    for r,source in zip(rows,original["rows"],strict=True):
        assert all(r[k] == v for k,v in source.items())
        c,p = cases[r["id"]],r["part"]
        assert r["q"] == c["q"] == p["question"]
        retrieved = [chunks[k] for k,_ in r["hits"]]
        rank = next((i for i,h in enumerate(retrieved,1) if c["source"] == h.source
                     and h.start_line <= c["line"] <= h.end_line),None)
        accepted = not p["refused"]
        e = p.get("evidence")
        authentic = False
        if accepted:
            ref, = p["citations"]
            chunk = chunks[ref]
            lines = (COURSE_NOTES / chunk.source).read_text(encoding="utf-8-sig").splitlines()
            authentic = (chunk in retrieved and e["source"] == chunk.source
                         and chunk.start_line <= e["start_line"] <= e["end_line"] <= chunk.end_line
                         and e["quote"] == p["answer"] == "\n".join(lines[e["start_line"]-1:e["end_line"]]))
        else:
            assert not e and not p.get("explanation") and not p["citations"] and p["answer"] is None
        key = r["id"]+"/"+r["mode"]
        grade = reviewed.get(key, "ungraded" if accepted else "refused")
        details.append(dict(id=r["id"],mode=r["mode"],question=c["q"],reference=c["key"],
                            rank=rank,accepted=accepted,authentic=authentic if accepted else None,
                            support=grade, explanation=p.get("explanation"),quote=p["answer"],
                            location=f"{e['source']}:{e['start_line']}" if e else None,
                            post_review_accept=bool(accepted and complete(r["q"],p["answer"])),
                            retrieval_ms=r["retrieval_ms"], answer_ms=r["answer_ms"],
                            total_ms=round(r["retrieval_ms"]+r["answer_ms"],3),
                            error=any("error" in call for call in r["calls"])))
    with (out/"audit.csv").open("w",encoding="utf-8-sig",newline="") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    summary = {}
    for mode in MODES:
        batch = [r for r in details if r["mode"] == mode]
        pos = [r for r in batch if r["id"].startswith("A")]
        neg = [r for r in batch if not r["id"].startswith("A")]
        accepted = [r for r in batch if r["accepted"]]
        assert len(pos)==22 and len(neg)==18
        summary[mode] = {
            "top1":sum(r["rank"]==1 for r in pos), "recall5_n":sum(bool(r["rank"]) for r in pos),
            "supported_answered":sum(r["accepted"] for r in pos),
            "accepted":len(accepted), "authentic":sum(r["authentic"] for r in accepted),
            "full_support":sum(r["support"]=="full" for r in accepted) if reviewed else None,
            "false_allows":[r["id"] for r in neg if r["accepted"]],
            "false_refusals":[r["id"] for r in pos if not r["accepted"]],
            "post_review_false_allows":[r["id"] for r in neg if r["post_review_accept"]],
            "post_review_supported_answered":sum(r["post_review_accept"] for r in pos),
            "errors":sum(r["error"] for r in batch),
            "retrieval_ms":timings(r["retrieval_ms"] for r in batch),
            "total_ms":timings(r["total_ms"] for r in batch),
            "when_answered_ms":timings(r["total_ms"] for r in accepted),
        }
    save(out/"summary.json",summary)
    if (out/"post-review.json").exists() and generation.get("policy","baseline") == "baseline":
        post = read(out/"post-review.json")
        if post["stats"]["answers_sha256"] == digest(answers):
            summarize_replay(out, details, post["records"])
    return summary


def summarize_replay(out, details, records):
    """Paired analysis only. Do not transfer semantic grades to changed explanations."""
    for before, after in zip(details, records, strict=True):
        assert (before["id"],before["mode"]) == (after["id"],after["mode"])
        assert not after["accepted"] or before["post_review_accept"]
    summary = {}
    for mode in MODES:
        batch = [x for x in records if x["mode"] == mode]
        accepted = [x for x in batch if x["accepted"]]
        summary[mode] = dict(
            records=len(batch),
            supported_answered=sum(x["id"].startswith("A") for x in accepted),
            false_allows=[x["id"] for x in accepted if not x["id"].startswith("A")],
            translated=sum(any(c["stage"]=="translate" for c in x["calls"]) for x in batch),
            extra_call_ms=timings(sum(c["ms"] for c in x["calls"]) for x in batch if x["calls"]),
            errors=sum(any("error" in c for c in x["calls"]) for x in batch))
    save(out/"post-summary.json",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    print(json.dumps(score(parser.parse_args().out),indent=2))
