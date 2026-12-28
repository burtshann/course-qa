"""CPU evaluation in two serial stages. Gold labels are read only by the scorer."""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter

from courseqa.api import COURSE_NOTES
from courseqa.corpus import load_chunks
from courseqa.local_vectors import LocalEmbeddings, fingerprint, identity
from courseqa.pipeline import Retriever, RetrievalConfig
from courseqa.runtime import MODELS, digest, worker
from courseqa.zh import chinese_terms

CASES = Path(__file__).with_name("zh40.json")
MODES = ("keyword", "vector", "hybrid")


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def retrieval(home, out):
    cases = read(CASES)
    random.Random(137).shuffle(cases)
    chunks = load_chunks(COURSE_NOTES)
    stats = {"cases_sha256": digest(CASES), "python_source": {p.name: digest(p)
             for p in sorted(Path("courseqa").glob("*.py"))}}
    rows = []
    with worker(home, "embed", stats) as endpoint:
        provider = LocalEmbeddings(endpoint, home / "index")
        index = Retriever(chunks, provider, RetrievalConfig(), chinese_terms)
        t = perf_counter()
        index.vector._index = provider.build_index(chunks)
        stats["index_ms"] = round((perf_counter()-t)*1000, 3)
        stats["cache"] = provider.cache_info
        for i, case in enumerate(cases):
            for mode in MODES[i%3:] + MODES[:i%3]:
                start = perf_counter()
                hits = index.search(case["q"], mode=mode, limit=5, for_answer=True)
                rows.append(dict(id=case["id"], q=case["q"], mode=mode,
                                 retrieval_ms=round((perf_counter()-start)*1000, 3),
                                 hits=[[h.chunk.chunk_id, h.score] for h in hits]))
        t = perf_counter()
        check = provider.build_index(chunks)
        stats["reload_ms"] = round((perf_counter()-t)*1000, 3)
        assert provider.cache_info["hit"] and check.vectors == index.vector._index.vectors
    save(out/"retrieval.json", {"stats":stats,"rows":rows})
    print("Retrieval complete",len(rows),stats["index_ms"],stats["embed"]["peak_working_set_MiB"])


def generation(home, out, demo=False):
    from courseqa.local_reader import Reader
    from courseqa.coverage import DemoReader
    from courseqa.api import answer_part
    payload = read(out/"retrieval.json")
    chunks = load_chunks(COURSE_NOTES)
    by_id = {c.chunk_id:c for c in chunks}
    stats = payload["stats"]
    assert stats["cases_sha256"] == digest(CASES)
    assert stats["cache"]["key"] == fingerprint(identity(chunks, MODELS["embed"]))
    run = {"retrieval_sha256":digest(out/"retrieval.json"),"reader_sha256":digest(Path("courseqa/local_reader.py"))}
    run["policy"] = "demo" if demo else "baseline"
    if demo:
        run["coverage_sha256"] = digest(Path("courseqa/coverage.py"))
    with worker(home, "chat", run) as endpoint, (out/"answers.jsonl").open("w", encoding="utf8") as log:
        for idx,row in enumerate(payload["rows"]):
            reader = (DemoReader if demo else Reader)(endpoint)
            selected = {k: by_id[k] for k,score in row["hits"]}
            start = perf_counter()
            answer = answer_part(row["q"], selected, reader.propose, reader.verify, reader)
            duration = round((perf_counter()-start)*1000, 3)
            rec = {**row, "answer_ms":duration, "calls":reader.calls,
                   "part":answer.model_dump(exclude_unset=True)}
            print(json.dumps(rec,ensure_ascii=False), file=log, flush=True)
            print(idx+1, row["id"],row["mode"],duration,answer.refused,flush=True)
    save(out/"generation.json", run)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["retrieval","generation","both"])
    p.add_argument("--home",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--demo",action="store_true",help="Use the full demo reader including coverage and translation")
    args=p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage != "generation":
        retrieval(args.home,args.out)
    if args.stage != "retrieval":
        generation(args.home,args.out,args.demo)
