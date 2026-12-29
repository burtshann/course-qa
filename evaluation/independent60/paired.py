"""Secondary diagnostics. Never substitute these subsets for the 60-query workload."""
from collections import Counter
from pathlib import Path
from argparse import ArgumentParser
import csv
import json
from bench import MODES, read, save, require
from score import process, times, rate


def diagnostics(out):
    process(out)
    raw = [json.loads(line) for line in (out/'answers.jsonl').read_bytes().splitlines()]
    rows = list(csv.DictReader((out/'audit.csv').open(encoding='utf-8-sig', newline='')))
    for row in rows:
        for k in ('accepted','positive','correct','error','supported','hit_all'):
            row[k]={'True':True,'False':False,'':None}[row[k]]
    complete = sorted({r['id'] for r in rows}-{r['id'] for r in rows if r['error']})
    result={'all_modes_no_error':complete,'modes':{}}
    for m in MODES:
        docs = [r for r in raw if r['mode']==m]
        total = [r for r in rows if r['mode']==m]
        modes={}
        for name,group in [('all',total),('available',[r for r in total if not r['error']]),
                           ('paired',[r for r in total if r['id'] in complete])]:
            pos=[r for r in group if r['positive']]
            neg=[r for r in group if not r['positive']]
            modes[name]=dict(n=len(group),correct_pos=rate(sum(bool(r['correct']) for r in pos),len(pos)),
                accepted_pos=sum(r['accepted'] for r in pos),errors_pos=sum(r['error'] for r in pos),
                errors_neg=sum(r['error'] for r in neg),
                false_allow=rate(sum(r['accepted'] for r in neg),len(neg)),
                proper_refusal=rate(sum(not r['accepted'] and not r['error'] for r in neg),len(neg)),
                total_ms=times(float(r['total_ms']) for r in group),
                positive_stages=dict(Counter(r['outcome'] for r in pos)),
                negative_stages=dict(Counter(r['outcome'] for r in neg)))
        hits=[key for r in docs for key,_ in r['hits']]
        modes['heading_only']=rate(sum(k.endswith(':1-2') for k in hits),len(hits))
        modes['errors']=dict(Counter(c['stage']+'/'+c['error'] for r in docs for c in r['calls'] if 'error' in c))
        modes['by_order']={}
        for n in range(3):
            group=[r for r in raw[n::3] if r['mode']==m]
            require(len(group)==20,'rotation')
            modes['by_order'][str(n+1)]=dict(errors=sum(r['part'].get('reason')=='model_error' for r in group),
                answered=sum(not r['part']['refused'] for r in group))
        result['modes'][m]=modes
    save(out/'paired.json',result)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('out',type=Path)
    diagnostics(p.parse_args().out)
