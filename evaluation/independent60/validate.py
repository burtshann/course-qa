"""Standalone checks for data, scorer, pairing and candidate integrity. No inference."""
import difflib
import io
import json
import subprocess
import tarfile
import tempfile
import shutil
import re
import unicodedata
from pathlib import Path

from bench import HERE, ROOT, LOCK, check, digest, plan, read, require
from paired import diagnostics
from score import coverage, authenticity, rate, times, summarize
from courseqa.pipeline import Retriever, RetrievalConfig
from courseqa.zh import chinese_terms


def norm(q):
    return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',q).casefold())


def verify_archive():
    source = HERE / 'results'
    batch = read(HERE / 'batch' / 'batch.json')
    require(batch['stats']['lock'] == LOCK and batch['stats']['script'] == digest(HERE / 'batch.py'),
            'batch provenance')
    require({r['request']['mode'] for r in batch['results']} == {'keyword', 'vector', 'hybrid'}
            and len(batch['results']) == 3, 'batch coverage')
    for row in batch['results']:
        require(row['status'] == 200 and [p['question'] for p in row['parts']] == row['request']['questions'],
                'batch order')
    retrieval = read(source / 'retrieval.json')['stats']
    generation = read(source / 'generation.json')
    require(retrieval['script'] == generation['script'] == digest(HERE / 'bench.py'), 'runner drift')
    require(read(HERE / 'lock.json')['frozen_utc'] < retrieval['start'] < retrieval['end']
            < generation['start'] < generation['end'], 'run chronology')
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp)
        for name in ('retrieval.json', 'generation.json', 'answers.jsonl', 'review.json'):
            shutil.copyfile(source / name, out / name)
        diagnostics(out)
        for name in ('audit.csv', 'summary.json', 'paired.json'):
            require(digest(source / name) == digest(out / name), 'replay differs: ' + name)


def main():
    chunks={c.chunk_id:c for c in check()}
    cases=read(HERE/'gold.json')
    require(len(cases)==len({norm(x['q']) for x in cases})==60,'new set duplicates')
    require({x['id'] for x in cases}=={f'{k}{n:02}' for k in 'ZXCMOR' for n in range(1,11)},'IDs')
    require([dict(id=x['id'],q=x['q']) for x in cases]==read(HERE/'queries.json'),'inputs')
    targets=[coverage(c,chunks) for c in cases]
    require([len(x) for x in targets].count(2)==5 and sum(map(len,targets))==45,'targets')
    # Only compare against the original tree, never this suite or local runs.
    commit = read(HERE/'lock.json')['commit']
    archive = subprocess.check_output(['git', 'archive', '--format=tar', commit], cwd=ROOT)
    old = {}
    texts = []
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:') as files:
        for entry in files:
            path = Path(entry.name)
            if not entry.isfile() or path.suffix not in ('.py','.html','.md','.json','.jsonl','.csv'):
                continue
            data = files.extractfile(entry).read().decode('utf-8')
            texts.append(norm(data))
            if entry.name in ('evaluation/questions.json', 'evaluation/evidence_boundary_cases.json',
                              'evaluation/zh40.json'):
                for r in json.loads(data):
                    old[r['id']] = r.get('q', r.get('question'))
    require(len(old) == 76, 'historical fixtures')
    for r,a in zip(cases,read(HERE/'novelty.json'),strict=True):
        s=norm(r['q'])
        require(not any(s in t for t in texts),r['id'])
        score,k=max((difflib.SequenceMatcher(None,s,norm(v)).ratio(),k) for k,v in old.items())
        require(a==dict(id=r['id'],nearest_id=k,similarity=round(score,4),prior=old[k]),'novelty')
    require(len(plan())==len({(r['id'],r['mode']) for r in plan()})==180,'plan')
    require(rate(0,0)['rate'] is None and times(range(1,61))['p95']==57,'denominators')
    e=cases[0]['evidence'][0]
    ref,=targets[0]
    part=dict(answer=e['quote'],citations=[ref],evidence=dict(source=e['source'],start_line=e['line'],
                                                             end_line=e['line'],quote=e['quote']))
    require(authenticity(part,[ref],chunks) and not authenticity(part,[],chunks),'candidate membership')
    part['evidence']['start_line']+=1
    require(not authenticity(part,[ref],chunks),'bad line')
    # Synthetic unit checks only. No simulated data are used in the reported results.
    common=dict(retrieval_ms=1,answer_ms=2,total_ms=3,targets=1,covered=1,hit_all=True,
                hit_first=True,recall=1,positive=True,accepted=False,correct=None,top5='x',
                error=False,authentic=False,supported=False,id='unit',outcome='unit')
    group=[dict(common,error=True,positive=False),dict(common,positive=False,accepted=True,correct=False),
           dict(common,positive=False),dict(common),dict(common,accepted=True,correct=True,authentic=True,supported=True)]
    s=summarize(group,True)['generation']
    require(s['proper_refusal']==rate(1,3) and s['false_refusal']==rate(1,2)
            and s['correct_or_proper_refusal']==rate(2,5) and s['wrong_given']==rate(1,2),'rates')
    out=HERE/'results'/'retrieval.json'
    if out.exists():
        index=Retriever(tuple(chunks.values()),None,RetrievalConfig(),chinese_terms)
        for r in read(out)['rows']:
            if r['mode']=='keyword':
                hits=index.search(r['q'],mode='keyword',limit=5,for_answer=True)
                require([[h.chunk.chunk_id,h.score] for h in hits]==r['hits'],r['id'])
    verify_archive()
    print('OK: replay, lock, corpus, labels, novelty, pairing, citation, timing, denominators, available BM25 rows')


if __name__=='__main__':
    main()
