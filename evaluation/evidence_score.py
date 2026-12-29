"""Audit the sealed candidate run. Requires a fresh, output-bound semantic review."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from courseqa.evidence_checks import subquestions
from courseqa.evidence_reader import CheckedPart
from courseqa.local_vectors import identity, fingerprint
from courseqa.runtime import MODELS
from evaluation.evidence_run import sources
from evaluation.independent60.bench import HERE, LOCK, MODES, check, digest, plan, read, require, save


def card_key(part):
    return hashlib.sha256(json.dumps(part,sort_keys=True).encode()).hexdigest()[:16]


def verify_part(part, chunks):
    """Reconstruct every quote from its original file position and retrieved id."""
    obj = CheckedPart.model_validate(part)
    if obj.refused:
        require(not obj.citations and all(x is None for x in
                (obj.evidence, obj.explanation, obj.claims, obj.answer)), "unsafe refusal")
        return
    require(not obj.reason and obj.claims and
            [c.question for c in obj.claims] == subquestions(obj.question), "missing claim")
    unique = {}
    for claim in obj.claims:
        ev = claim.evidence
        require(claim.chunk_id in chunks and claim.explanation.strip(), "unretrieved claim")
        chunk = chunks[claim.chunk_id]
        require(chunk.source == ev.source and chunk.heading == ev.heading and
                chunk.start_line <= ev.start_line <= ev.end_line <= chunk.end_line, "source")
        lines = chunk.text.splitlines()
        text = "\n".join(lines[ev.start_line-chunk.start_line:ev.end_line-chunk.start_line+1])
        require(ev.quote == text and text.strip(), "non-verbatim claim")
        unique[claim.chunk_id,ev.start_line,ev.end_line] = ev
    require(obj.citations == list(dict.fromkeys(c.chunk_id for c in obj.claims)), "citation ids")
    require(obj.answer == "\n".join(e.quote for e in unique.values()), "quotes")
    require(obj.explanation == "\n".join(c.explanation for c in obj.claims), "display")
    require(obj.evidence == (next(iter(unique.values())) if len(unique)==1 else None), "singular field")


def validate(out):
    chunks = {c.chunk_id:c for c in check()}
    data = read(out/"retrieval.json")
    g = read(out/"generation.json")
    require(g["sources"]==sources() and g["lock"]==data["stats"]["lock"]==LOCK, "run origin")
    require(data["stats"]["cache"]["key"]==fingerprint(identity(chunks.values(),MODELS["embed"])), "index")
    require(g["retrieval_sha256"]==digest(out/"retrieval.json") and
            g["answers_sha256"]==digest(out/"answers.jsonl"), "raw digest")
    rows = [json.loads(line) for line in (out/"answers.jsonl").read_bytes().splitlines()]
    for r,h,q in zip(rows,data["rows"],plan(),strict=True):
        require(all(h[k]==v for k,v in q.items()) and all(r[k]==v for k,v in h.items()), "order")
        ids = [k for k,_ in r["hits"]]
        require(len(ids)==len(set(ids))<=5 and set(ids)<=chunks.keys(), "retrieved ids")
        require(r["part"]["question"]==q["q"] and r["answer_ms"]>=0 and h["retrieval_ms"]>=0, "input")
        require(sum(d["calls"] for d in r["decisions"])==len(r["calls"]), "trace")
        verify_part(r["part"],{key:chunks[key] for key in ids})
    return rows,g["answers_sha256"]


def form(rows, sha, cases):
    cards = {}
    for r in rows:
        part = r["part"]
        if not part["refused"]:
            key = card_key(part)
            card = dict(id=r["id"], question=r["q"], reference=cases[r["id"]]["reference"],
                        claims=part["claims"], correct=None, supported_by_claims=None, note="")
            require(key not in cards or cards[key]==card, "duplicate review key")
            cards[key]=card
    return dict(answers_sha256=sha, grades=dict(sorted(cards.items())))


def audit(rows, cases, blank, graded):
    require(graded["answers_sha256"]==blank["answers_sha256"] and
            graded["grades"].keys()==blank["grades"].keys(), "review digest or keys")
    for key,card in blank["grades"].items():
        g=graded["grades"][key]
        require(all(g[k]==card[k] for k in ("id","question","reference","claims")), "changed review input")
        require(type(g["correct"]) is bool and type(g["supported_by_claims"]) is bool and
                g["note"].strip() and (not g["supported_by_claims"] or g["correct"]), "missing review")
        require(not g["correct"] or cases[card["id"]]["expected"]=="answer", "negative accepted")
    result=[]
    for r in rows:
        p=r["part"]
        accepted=not p["refused"]
        positive=cases[r["id"]]["expected"]=="answer"
        grade=graded["grades"][card_key(p)] if accepted else {}
        right=bool(grade.get("correct"))
        errors=[c["error"] for c in r["calls"] if "error" in c]
        fault=bool(errors) or p.get("reason") in ("model_error","retrieval_error")
        require(not (accepted and fault), "fault leaked")
        if fault:
            status="error"
        elif accepted:
            status="correct" if right else "wrong" if positive else "false_allow"
        else:
            status="false_refusal" if positive else "proper_refusal"
        stage=r["decisions"][-1]["stage"] if r["decisions"] else p.get("reason")
        supported=grade.get("supported_by_claims")
        locations=[f"{c['evidence']['source']}:{c['evidence']['start_line']}-{c['evidence']['end_line']}"
                   for c in p.get("claims",[])]
        result.append(dict(id=r["id"],mode=r["mode"],question=r["q"],positive=positive,
            accepted=accepted,outcome=status,stage=stage,correct=grade.get("correct"),
            authentic=True if accepted else None,
            single_support=(supported and bool(p.get("evidence"))) if accepted else None,
            joint_support=supported,explanation=p.get("explanation"),location=" | ".join(locations),
            quote=p.get("answer"),note=grade.get("note"),errors=" ".join(errors),
            timeout="TimeoutError" in errors,retrieval_ms=r["retrieval_ms"],answer_ms=r["answer_ms"],
            total_ms=r["retrieval_ms"]+r["answer_ms"]))
    return sorted(result,key=lambda r:(r["id"],MODES.index(r["mode"])))

def summarize(rows):
    latency=sorted(r["total_ms"] for r in rows)
    return dict(n=len(rows),positive=sum(r["positive"] for r in rows),
                given=sum(r["accepted"] for r in rows),outcomes=dict(Counter(r["outcome"] for r in rows)),
                timeouts=sum(r["timeout"] for r in rows),
                refusals=dict(Counter(r["stage"] for r in rows if r["outcome"]=="false_refusal")),
                authentic=sum(bool(r["authentic"]) for r in rows),
                single_support=sum(bool(r["single_support"]) for r in rows),
                joint_support=sum(bool(r["joint_support"]) for r in rows),
                total_ms=dict(p50=statistics.median(latency),p95=latency[math.ceil(len(rows)*.95)-1],
                              maximum=max(latency)))


def export(dest, rows):
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/"audit.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary={}
    for m in (*MODES,"all"):
        group=[r for r in rows if r["mode"]==m or m=="all"]
        summary[m]=summarize(group)
        summary[m]["categories"]={k:summarize([r for r in group if r["id"].startswith(k)]) for k in "ZXCMOR"}
    save(dest/"summary.json",summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path,help="fresh folder, or path for a blank JSON review")
    parser.add_argument("--review",type=Path,help="completed review; omit to request an empty form")
    args=parser.parse_args()
    require(not args.output.exists(),"use a new path")
    rows,sha=validate(args.run)
    cases={c["id"]:c for c in read(HERE/"gold.json")}
    blank=form(rows,sha,cases)
    if args.review:
        export(args.output,audit(rows,cases,blank,read(args.review)))
    else:
        save(args.output,blank)
    print("Verified",len(rows),"requests and",len(blank["grades"]),"distinct answers.")


if __name__=="__main__":
    main()
