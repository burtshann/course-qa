"""Windows regression on the unchanged PR #8 workload. Run as a module from repo root."""
import argparse
import json
import platform
import time
from pathlib import Path

from evaluation.independent60 import bench
from courseqa.evidence_reader import Trace, answer_checked


def sources():
    # bench.check() pins the original runtime. Include the additional modules
    # that select, extract and verify claims in answer_checked().
    paths = (
        "courseqa/evidence_reader.py",
        "courseqa/evidence_checks.py",
        "courseqa/evidence_facts.py",
        "courseqa/evidence_bindings.py",
        "courseqa/evidence_relations.py",
        "evaluation/evidence_run.py",
    )
    return {name: bench.digest(bench.ROOT / name) for name in paths}


def run(home, out):
    bench.require(not out.exists(), "use a fresh output directory")
    chunks = {c.chunk_id:c for c in bench.check()}
    source = sources()
    # Use the original retrieval benchmark, including its independent input guards.
    bench.run(home, out, retrieval_only=True)
    retrieval = bench.read(out / "retrieval.json")
    rows = retrieval["rows"]
    bench.require(retrieval["stats"]["lock"] == bench.LOCK and
                  [{k:r[k] for k in ("id","mode","q")} for r in rows] == bench.plan(), "order")
    stats = dict(start=bench.now(), sources=source, lock=bench.LOCK, policy="evidence",
                 retrieval_sha256=bench.digest(out / "retrieval.json"))
    with bench.worker(home, "chat", stats, out) as endpoint, (out / "answers.jsonl").open("xb") as log:
        for n, row in enumerate(rows, 1):
            hits = {k:chunks[k] for k,_ in row["hits"]}
            trace = Trace()
            start = time.perf_counter_ns()
            part = answer_checked(row["q"], hits, endpoint, trace)
            elapsed = (time.perf_counter_ns()-start)/1e6
            rec = dict(**row,answer_ms=elapsed,calls=trace.calls,decisions=trace.decisions,
                       part=part.model_dump(exclude_unset=True))
            log.write((json.dumps(rec,ensure_ascii=False)+"\n").encode())
            log.flush()
            print(bench.now(), n, row["id"], row["mode"], round(elapsed),
                  part.reason or "answered", flush=True)
    bench.check()
    bench.require(sources() == source, "candidate changed during inference")
    stats.update(end=bench.now(),answers_sha256=bench.digest(out/"answers.jsonl"))
    bench.save(out/"generation.json",stats)
    bench.save(out/"host.json",dict(system=platform.system(),release=platform.release(),
                                    processor=platform.processor(),python=platform.python_version()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.home.resolve(), args.out.resolve())
