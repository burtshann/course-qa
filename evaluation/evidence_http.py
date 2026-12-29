"""Additional real API checks. Excluded from the 180 primary observations."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from fastapi.testclient import TestClient

from courseqa.evidence_demo import build
from evaluation.evidence_score import verify_part
from evaluation.evidence_run import sources
from evaluation.independent60.bench import HERE, LOCK, MODES, check, digest, now, read, require, save, worker


def main(home, out):
    chunks = {c.chunk_id:c for c in check()}
    queries = {x["id"]:x["q"] for x in read(HERE/"queries.json")}
    requests = [(mode,["O01","Z01"]) for mode in MODES]
    requests.extend([("keyword",["M09","M03"]), ("hybrid",["M09","X10","R07","Z10"])])
    out.mkdir(parents=True,exist_ok=False)
    stats=dict(start=now(),lock=LOCK,sources=sources())
    for path in (Path(__file__),Path("courseqa/evidence_scope.py"),Path("courseqa/evidence_demo.py"),
                 Path("courseqa/evidence.html")):
        stats["sources"][path.name]=digest(path)
    results=[]
    with ExitStack() as stack:
        embed=stack.enter_context(worker(home,"embed",stats,out))
        chat=stack.enter_context(worker(home,"chat",stats,out))
        client=stack.enter_context(TestClient(build(out,embed,chat)))
        require(client.get("/evidence").status_code==200,"page")
        for mode,ids in requests:
            questions=[queries[k] for k in ids]
            payload=dict(questions=questions,mode=mode,limit=5)
            start=perf_counter()
            response=client.post("/answer/evidence",json=payload)
            elapsed=(perf_counter()-start)*1000
            response.raise_for_status()
            parts=response.json()["parts"]
            require([p["question"] for p in parts]==questions,"wrong order")
            for part in parts:
                verify_part(part,{h["chunk_id"]:chunks[h["chunk_id"]] for h in part["candidates"]})
            results.append(dict(ids=ids,request=payload,status=response.status_code,parts=parts,wall_ms=elapsed))
            print(mode,ids,[(p.get("reason"),p.get("explanation")) for p in parts],flush=True)
    stats["end"]=now()
    save(out/"batch.json",dict(stats=stats,results=results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    main(args.home.resolve(),args.out.resolve())
