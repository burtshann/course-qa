"""Supplemental cross-platform BM25 check. Does not alter the PR archive or its validator."""
import math

from courseqa.pipeline import Retriever, RetrievalConfig
from courseqa.zh import chinese_terms
from evaluation.independent60.bench import HERE, check, plan, read, require


def compare_hits(actual, archived):
    require([k for k,_ in actual]==[k for k,_ in archived],"candidate membership or rank changed")
    diffs=[]
    for (_,x),(_,y) in zip(actual,archived,strict=True):
        require(math.isfinite(x) and math.isfinite(y),"nonfinite BM25")
        require(abs(x-y)<=2*max(math.ulp(x),math.ulp(y)),"score differs by more than two binary steps")
        diffs.append(abs(x-y))
    return max(diffs,default=0.0)


def main():
    index=Retriever(check(),None,RetrievalConfig(),chinese_terms)
    recorded=read(HERE/"results"/"retrieval.json")["rows"]
    changes={}
    total=0
    for q,r in zip(plan(),recorded,strict=True):
        require(all(q[k]==r[k] for k in q),"workload")
        if q["mode"]!="keyword":
            continue
        total+=1
        hits=index.search(q["q"],mode="keyword",limit=5,for_answer=True)
        delta=compare_hits([(h.chunk.chunk_id,h.score) for h in hits],r["hits"])
        if delta:
            changes[q["id"]]=delta
    require(total==60,"incomplete comparison")
    print("BM25 ranks identical:",total,"rounding-only:",len(changes),"max delta:",max(changes.values(),default=0))
    print("Affected IDs:",sorted(changes))


if __name__=="__main__":
    main()
