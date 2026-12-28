"""Paired replay on frozen responses. Never use gold data to make release decisions."""
import argparse
import json
from pathlib import Path

from courseqa.coverage import DemoReader, complete
from courseqa.grounding import Excerpt
from courseqa.runtime import worker, digest
from evaluation.zh_run import save


def replay(home, out):
    log = out/"answers.jsonl"
    records = []
    stats = {"answers_sha256":digest(log)}
    with worker(home,"chat",stats) as endpoint:
        for line in log.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            p = row["part"]
            reader = DemoReader(endpoint)
            ok = False
            if not p["refused"] and complete(row["q"], p["answer"]):
                reader.explanation = p["explanation"]
                try:
                    ok = reader.localize(row["q"],p["answer"],Excerpt(p["citations"][0],p["answer"]))
                except Exception:
                    ok = False
            records.append(dict(id=row["id"],mode=row["mode"],accepted=ok,
                                explanation=reader.explanation if ok else None,calls=reader.calls))
    save(out/"post-review.json",dict(stats=stats,records=records))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    replay(args.home,args.out)
