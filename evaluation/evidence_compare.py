"""Compare a reviewed Windows baseline to primary inference and the final pure scope filter."""
import argparse
import csv
import json
from pathlib import Path

from courseqa.evidence_reader import CheckedPart
from courseqa.evidence_scope import apply_scope, conflicting_claim
from evaluation.evidence_score import audit, export, form, validate
from evaluation.independent60.bench import HERE, LOCK, digest, read, require, save


def baseline_rows(folder):
    meta=read(folder/"generation.json")
    require(meta["retrieval_sha256"]==digest(folder/"retrieval.json")
            and read(folder/"retrieval.json")["stats"]["lock"]==LOCK, "baseline retrieval")
    require(meta["answers_sha256"]==digest(folder/"answers.jsonl")
            ==read(folder/"review.json")["answers_sha256"], "baseline review")
    with (folder/"audit.csv").open(encoding="utf-8-sig",newline="") as f:
        old={(r["id"],r["mode"]):r for r in csv.DictReader(f)}
    require(len(old)==180,"baseline coverage")
    for r in old.values():
        r["outcome"]=dict(no_hits="refusal",no_options="refusal",verify_veto="refusal",
                          coverage_veto="refusal",draft_abstain_or_invalid="refusal",
                          translation_failed="refusal").get(r["outcome"],r["outcome"])
        if r["outcome"]=="refusal":
            r["outcome"]="false_refusal" if r["positive"]=="True" else "proper_refusal"
    return old


def compare(base,run,review,dest):
    require(not dest.exists(),"use a fresh output path")
    raw,sha=validate(run)
    cases={c["id"]:c for c in read(HERE/"gold.json")}
    initial=audit(raw,cases,form(raw,sha,cases),read(review))
    by_key={(r["id"],r["mode"]):r for r in raw}
    old=baseline_rows(base)
    decisions=[]
    paired=[]
    final=[]
    for first in initial:
        key=first["id"],first["mode"]
        r=by_key[key]
        b=old[key]
        require(b["question"]==r["q"] and b["top5"].split()==[k for k,_ in r["hits"]],"unpaired retrieval")
        before=CheckedPart.model_validate(r["part"])
        after=apply_scope(before)
        public=after.model_dump(exclude_unset=True)
        require(public==r["part"] or (not before.refused and after.refused), "post-filter only")
        now=dict(first)
        if before!=after:
            require(not after.citations and not after.answer and not after.claims and not after.explanation,
                    "partial release")
            now.update(outcome="false_refusal" if first["positive"] else "proper_refusal",
                       stage="scope_veto",accepted=False,correct=None,authentic=None,
                       single_support=None,joint_support=None,explanation=None,quote=None,location="",
                       note="引文只说明另一子问的主题。最后一道语境检查拒绝整条输入。")
        final.append(now)
        decisions.append(dict(id=key[0],mode=key[1],veto_index=conflicting_claim(before),part=public))
        paired.append(dict(id=key[0],mode=key[1],question=r["q"],baseline=b["outcome"],
                           raw=first["outcome"],final=now["outcome"],baseline_support=b["supported"],
                           single_support=now["single_support"],joint_support=now["joint_support"],
                           stage=now["stage"],baseline_ms=b["total_ms"],candidate_ms=now["total_ms"],
                           baseline_text=b["explanation"],candidate_text=now["explanation"],
                           locations=now["location"],note=now["note"]))
    export(dest/"raw",initial)
    export(dest/"final",final)
    save(dest/"responses.json",dict(answers_sha256=sha,review_sha256=digest(review),
         filter_sha256=digest(Path("courseqa/evidence_scope.py")),results=decisions))
    with (dest/"paired.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(paired[0]))
        w.writeheader()
        w.writerows(paired)
    print("Checked 180 paired requests.",sum(x["raw"]!=x["final"] for x in paired),"scope vetoes.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("baseline","run","review","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    compare(args.baseline,args.run,args.review,args.output)
