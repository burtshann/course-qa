"""Supplemental /answer check with two distinct questions. Excluded from main scores."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from bench import HERE, MODES, LOCK, worker, check, now, read, save, require, digest
from courseqa.cpu_demo import build
from fastapi.testclient import TestClient


def main(home,out):
    check()
    queries={r['id']:r['q'] for r in read(HERE/'queries.json')}
    ids=['O01','Z01']
    questions=[queries[i] for i in ids]
    stats=dict(lock=LOCK,start=now(),script=digest(Path(__file__)))
    out.mkdir(parents=True)
    results=[]
    with ExitStack() as stack:
        embed=stack.enter_context(worker(home,'embed',stats,out))
        chat=stack.enter_context(worker(home,'chat',stats,out))
        client=stack.enter_context(TestClient(build(out,embed,chat)))
        for mode in MODES:
            payload=dict(questions=questions,mode=mode,limit=5)
            t=perf_counter()
            response=client.post('/answer',json=payload)
            ms=1000*(perf_counter()-t)
            response.raise_for_status()
            parts=response.json()['parts']
            require([p['question'] for p in parts]==questions,'order')
            results.append(dict(ids=ids,request=payload,status=response.status_code,parts=parts,wall_ms=ms))
            print(mode,[(p.get('reason'),p.get('explanation')) for p in parts],flush=True)
            save(out/'batch.json',dict(stats=stats,results=results))
    stats['end']=now()
    save(out/'batch.json',dict(stats=stats,results=results))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--home',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    main(a.home.resolve(),a.out.resolve())
