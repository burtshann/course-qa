"""Verify a sealed run, create a blinded review form, and export paired diagnostics."""
import argparse
import csv
import json
import math
import statistics
from collections import Counter
from hashlib import sha256
from pathlib import Path

from bench import HERE, ROOT, LOCK, MODES, check, digest, plan, read, require, save
from courseqa.local_vectors import identity, fingerprint
from courseqa.runtime import MODELS
from courseqa.coverage import complete


def times(samples):
    v = sorted(samples)
    return dict(n=len(v), p50=statistics.median(v), p95=v[math.ceil(.95*len(v))-1],
                mean=statistics.mean(v), max=max(v)) if v else None


def rate(num,den):
    return dict(n=num, d=den, rate=num/den if den else None)


def coverage(case, chunks):
    targets = set()
    for e in case['evidence']:
        chunk, = (c for c in chunks.values() if c.source == e['source']
                  and c.start_line <= e['line'] <= c.end_line)
        require(chunk.text.splitlines()[e['line']-chunk.start_line]==e['quote'], 'bad gold location')
        targets.add(chunk.chunk_id)
    require(bool(targets)==(case['expected']=='answer'), 'inconsistent gold')
    return targets


def authenticity(part, hits, chunks):
    e = part.get('evidence')
    ids = part['citations']
    if not e or len(ids)!=1 or ids[0] not in hits:
        return False
    c = chunks[ids[0]]
    lo,hi=e['start_line'],e['end_line']
    return (e['source']==c.source and c.start_line<=lo<=hi<=c.end_line
            and e['quote']==part['answer']=='\n'.join(c.text.splitlines()[lo-c.start_line:hi-c.start_line+1]))


def label_id(row):
    # Identical displayed answers to the same question share a grade across modes.
    p = row['part']
    key = [row['id'],p.get('explanation'),p.get('answer'),p.get('evidence')]
    return sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()[:16]


def process(out, form=False):
    chunks = {c.chunk_id:c for c in check()}
    cases = {c['id']:c for c in read(HERE/'gold.json')}
    targets = {k:coverage(v,chunks) for k,v in cases.items()}
    d = read(out/'retrieval.json')
    rows = d['rows']
    require(d['stats']['lock']==LOCK,'run lock')
    bm = len(rows)==60
    expected = [r for r in plan() if not bm or r['mode']=='keyword']
    require([{k:r[k] for k in ('id','mode','q')} for r in rows]==expected,'order/coverage')
    if not bm:
        require(d['stats']['cache']['key']==fingerprint(identity(chunks.values(),MODELS['embed'])), 'index')
    for r in rows:
        ids=[h[0] for h in r['hits']]
        require(len(ids)==len(set(ids))<=5 and set(ids)<=chunks.keys(),'hits')
        require(r['q']==cases[r['id']]['q'] and r['retrieval_ms']>=0,'query')
    live=(out/'answers.jsonl').exists()
    labels={}
    if live:
        generation = read(out/'generation.json')
        sha = digest(out/'answers.jsonl')
        require(generation['answers_sha256']==sha and generation['retrieval_sha256']==digest(out/'retrieval.json'),'run hash')
        answers=[json.loads(line) for line in (out/'answers.jsonl').read_bytes().splitlines()]
        cards={}
        for r,a in zip(rows,answers,strict=True):
            p=a['part']
            require(all(a[k]==v for k,v in r.items()) and p['question']==r['q'] and a['answer_ms']>=0,'answer linkage')
            if p['refused']:
                require(not p.get('evidence') and not p['citations'] and p['answer'] is None and not p.get('explanation'),'refusal payload')
            else:
                c=cases[r['id']]
                cards[label_id(a)]=dict(id=r['id'], q=r['q'], reference=c['reference'],
                                        explanation=p['explanation'], evidence=p.get('evidence'),
                                        correct=None, supported=None, note='')
        if form:
            require(not (out/'review.json').exists(),'review exists')
            save(out/'review.json',dict(answers_sha256=sha,grades=dict(sorted(cards.items()))))
            print('Review unique outputs:',len(cards))
            return
        review=read(out/'review.json')
        labels=review['grades']
        require(review['answers_sha256']==sha and labels.keys()==cards.keys(),'review linkage')
        for key,g in labels.items():
            require(all(g[k]==v for k,v in cards[key].items() if k not in ('correct','supported','note')),key)
            require(all(type(g[k]) is bool for k in ('correct','supported')) and g['note'].strip(),key)
            require(not g['supported'] or g['correct'],key)
            require(not g['correct'] or targets[g['id']],key)
        rows=answers
    elif form:
        raise ValueError('no answers')
    details=[]
    for r in rows:
        key=r['id']
        c=cases[key]
        required=targets[key]
        hits=[h[0] for h in r['hits']]
        found=required.intersection(hits)
        item=dict(id=key,mode=r['mode'],category=c['category'],question=r['q'],reference=c['reference'],
                  positive=bool(required),gold=' '.join(sorted(required)),top5=' '.join(hits),
                  targets=len(required),covered=len(found),missing=' '.join(sorted(required-found)),
                  recall=len(found)/len(required) if required else None,
                  hit_all=found==required if required else None,
                  hit_first=bool(hits and hits[0] in required) if required else None,
                  retrieval_ms=r['retrieval_ms'])
        if live:
            p=r['part']
            accepted=not p['refused']
            error=any('error' in call for call in r['calls']) or p.get('reason') in ('model_error','retrieval_error')
            g=labels[label_id(r)] if accepted else {}
            evidence=p.get('evidence') or {}
            auth=authenticity(p,hits,chunks) if accepted else None
            calls=r['calls']
            if accepted:
                stage='correct' if g['correct'] else 'wrong' if required else 'false_allow'
            elif error:
                stage='error'
            elif not hits:
                stage='no_hits'
            elif not calls:
                stage='no_options'
            elif calls[-1]['stage']=='draft':
                stage='draft_abstain_or_invalid'
            elif calls[-1]['stage']=='translate':
                stage='translation_failed'
            elif calls[-1]['output'].strip()=='1':
                stage='coverage_veto'
            else:
                stage='verify_veto'
            item.update(accepted=accepted,error=error,outcome=stage,reason=p.get('reason'),
                        correct=g.get('correct'),authentic=auth,
                        supported=auth and g['supported'] if accepted else None,
                        note=g.get('note'),explanation=p.get('explanation'),
                        location=f"{evidence['source']}:{evidence['start_line']}" if evidence else '',
                        quote=p['answer'],answer_ms=r['answer_ms'],total_ms=r['retrieval_ms']+r['answer_ms'])
        details.append(item)
    details.sort(key=lambda x:(x['id'],x['mode']))
    with (out/'audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(details[0]))
        w.writeheader()
        w.writerows(details)
    summary={}
    for m in MODES:
        group=[x for x in details if x['mode']==m]
        if group:
            summary[m]=summarize(group,live)
            summary[m]['categories']={k:summarize([x for x in group if x['id'][0]==k],live) for k in 'ZXCMOR'}
        else:
            summary[m]=None
    save(out/'summary.json',summary)
    print('Scored',len(details),'rows. Generation tested:',live)


def summarize(group,live):
    pos=[x for x in group if x['positive']]
    neg=[x for x in group if not x['positive']]
    result=dict(n=len(group),pos=len(pos),neg=len(neg),
                recall5_macro=statistics.mean(x['recall'] for x in pos) if pos else None,
                recall5_all=rate(sum(x['hit_all'] for x in pos),len(pos)),
                recall5_micro=rate(sum(x['covered'] for x in pos),sum(x['targets'] for x in pos)),
                first_any=rate(sum(x['hit_first'] for x in pos),len(pos)),
                missing_ids=[x['id'] for x in pos if not x['hit_all']],
                neg_with_hits=rate(sum(bool(x['top5']) for x in neg),len(neg)),
                retrieval_ms=times(x['retrieval_ms'] for x in group),generation=None)
    if live:
        given=[x for x in group if x['accepted']]
        right=sum(x['correct'] for x in given)
        wrong=len(given)-right
        refusals=sum(not x['accepted'] and not x['error'] for x in neg)
        result['generation']=dict(
            errors=sum(x['error'] for x in group),
            correct_pos=rate(right,len(pos)), correct_given=rate(right,len(given)),
            correct_or_proper_refusal=rate(right+refusals,len(group)),
            authentic=rate(sum(x['authentic'] for x in given),len(given)),
            full_support=rate(sum(x['supported'] for x in given),len(given)),
            wrong_all=rate(wrong,len(group)), wrong_given=rate(wrong,len(given)),
            wrong_pos=rate(sum(x['accepted'] for x in pos)-right,len(pos)),
            false_allow=rate(sum(x['accepted'] for x in neg),len(neg)),
            proper_refusal=rate(refusals,len(neg)),
            refused_flag=rate(len(group)-len(given),len(group)),
            refusal_no_error=rate(sum(not x['accepted'] and not x['error'] for x in group),len(group)),
            false_refusal=rate(sum(not x['accepted'] and not x['error'] for x in pos),len(pos)),
            outcomes=dict(Counter(x['outcome'] for x in group)),
            answer_ms=times(x['answer_ms'] for x in group),total_ms=times(x['total_ms'] for x in group),
            answered_total_ms=times(x['total_ms'] for x in given))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--form',action='store_true')
    a=p.parse_args()
    process(a.out,a.form)
