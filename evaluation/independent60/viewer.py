"""Build an offline, self-contained side-by-side reader from a scored run."""
import csv
import html
import json
import sys
from pathlib import Path

base=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else base/'results'
cases=json.loads((base/'gold.json').read_bytes())
audit={(r['id'],r['mode']):r for r in csv.DictReader((out/'audit.csv').open(encoding='utf-8-sig',newline=''))}
rows={(r['id'],r['mode']):r for r in map(json.loads,(out/'answers.jsonl').read_bytes().splitlines())}
labels={'error':'超时','correct':'答对','false_allow':'应拒未拒','wrong':'答错','coverage_veto':'完整性否决',
        'verify_veto':'复核否决','no_hits':'无候选','no_options':'无可用正文','draft_abstain_or_invalid':'未给出有效草稿','translation_failed':'翻译未通过'}
esc=lambda s:html.escape(str(s))
modes={'keyword':'BM25','vector':'向量','hybrid':'RRF'}
doc=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CourseQA 独立评测 · 逐题对照</title>
<style>
*{box-sizing:border-box}body{background:#f3f5f6;color:#14293d;font:15px/1.6 system-ui,sans-serif;margin:0}header,main{width:min(1240px,95%);margin:auto}
header{padding:32px 0 15px}h1{margin:0;font-size:27px}small,.meta{color:#506779}nav{position:sticky;top:0;background:#f3f5f6;z-index:2;border-bottom:1px solid #d9e0e5;padding:12px 0;display:flex;gap:8px;flex-wrap:wrap;align-items:center}
input,select{background:white;border:1px solid #acbcc7;color:inherit;border-radius:6px;padding:8px;max-width:100%;font:inherit}input{flex:1;min-width:155px}article{background:white;border:1px solid #dae2e7;margin:14px 0;border-radius:10px;overflow:hidden;overflow-wrap:anywhere}
summary{cursor:pointer;padding:14px;display:grid;grid-template-columns:60px 1fr repeat(3,114px);gap:8px;align-items:center}summary:hover{background:#f8fbfd}summary b{color:#11645f}summary span,em{font-style:normal;font-size:13px;text-align:center;border-radius:5px;padding:5px 3px;font-weight:600}
.good{background:#dbf1e9;color:#06574a}.bad{background:#ffdfd9;color:#a22a1c}.error{background:#eee9f6;color:#61417d}.miss{background:#fff1cd;color:#77500e}
.gold{padding:16px;background:#f4f9fa;border-top:1px solid #e0e8ef}.cols{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}section{padding:16px;border-right:1px solid #dfe6ed}h3{margin:0 0 10px}blockquote{margin:8px 0;padding-left:12px;border-left:3px solid #84a6b5;color:#365064;font-size:14px}ol{padding-left:21px;font-size:13px}p{margin:7px 0}code{font-size:13px}
@media(max-width:830px){.cols{grid-template-columns:1fr}section{border-top:1px solid #dfe6ed}summary{grid-template-columns:repeat(3,1fr)}summary b,summary strong{grid-column:1/-1}nav{position:static}}
</style><header><small>CourseQA　/　v0.1.0　/　b97a51f</small><h1>60 道新题的三路回答</h1>
<p>展开任一行，查看金标和实际调用。绿色表示答对或正确拒答，黄色表示有据题被拒，红色表示误答，紫色表示超时。</p>
<div class="meta">“召回”按命中的目标段计。应拒题无目标。草稿和审核结果只供诊断，用户收到的解释单列。</div></header>
<main><nav><input id="search" placeholder="搜索题号、问题或回答" aria-label="搜索"><select id="category" aria-label="题型"><option value="">全部题型</option>''']
for k,v in dict.fromkeys((c['id'][0],c['category']) for c in cases):
    doc.append(f'<option value="{k}">{v}</option>')
doc.append('''</select><select id="filter" aria-label="筛选"><option value="">全部结果</option><option value="bad">有误答</option><option value="error">有超时</option><option value="clean">三路无故障</option><option value="miss">有误拒</option><option value="lost">有漏检</option></select><b id="count">60 题</b></nav>''')
for c in cases:
    i=c['id']
    flags=set()
    status=[]
    blocks=[]
    for mode,name in modes.items():
        a=audit[i,mode]
        r=rows[i,mode]
        p=r['part']
        code=a['outcome']
        positive=bool(c['evidence'])
        if code=='error': kind='error'
        elif code in ('wrong','false_allow'):kind='bad'
        elif positive and p['refused']:kind='miss'
        else:kind='good'
        flags.add(kind)
        if a['missing']:flags.add('lost')
        state={'good':'答对' if positive else '正确拒答','bad':'误答','miss':'误拒','error':'超时'}[kind]
        status.append(f'<span class="{kind}">{name} · {state}</span>')
        recall=a['covered']+'/'+a['targets'] if positive else '不适用'
        blocks.append(f'<section><h3>{name}　<em class="{kind}">{labels[code]}</em></h3>')
        blocks.append(f'<div class="meta">召回 {recall} · 检索 {r["retrieval_ms"]:.2f} ms · 合计 {float(a["total_ms"])/1000:.2f} s</div>')
        if p['refused']:
            blocks.append('<p><b>未提供答案</b></p>')
        else:
            blocks.append(f'<p><b>{esc(a["explanation"])}</b></p><code>{esc(a["location"])}</code><blockquote>{esc(a["quote"])}</blockquote><p>{esc(a["note"])}</p>')
        blocks.append('<b>候选及分数</b><ol>')
        for key,score in r['hits']:
            mark=' ✓' if key in a['gold'].split() else ''
            blocks.append(f'<li><code>{esc(key)}</code>　{score:.5g}{mark}</li>')
        blocks.append('</ol><b>内部调用</b>')
        for call in r['calls']:
            blocks.append(f'<p><small>{call["stage"]} · {call["ms"]/1000:.2f} s</small><br>{esc(call.get("output",call.get("error")))}</p>')
        if not r['calls']:blocks.append('<p>未请求生成模型</p>')
        blocks.append('</section>')
    if 'error' not in flags:flags.add('clean')
    gold=''.join(f'<blockquote><code>{esc(e["source"])}:{e["line"]}</code>　{esc(e["quote"])}</blockquote>' for e in c['evidence'])
    doc.append(f'<article id="{i}" data-group="{i[0]}" data-flags="{" ".join(sorted(flags))}"><details><summary><b>＋ {i}</b><strong>{esc(c["q"])}</strong>{"".join(status)}</summary><div class="gold"><small>{c["category"]}　/　参考答案</small><br>{esc(c["reference"])}{gold}</div><div class="cols">{"".join(blocks)}</div></details></article>')
doc.append('''</main><script>
const pick=id=>document.getElementById(id),all=[...document.querySelectorAll("article")];
function filterRows(){let n=0;for(const el of all){el.hidden=!(el.dataset.group.includes(pick("category").value)&&el.dataset.flags.includes(pick("filter").value)&&el.textContent.toLowerCase().includes(pick("search").value.trim().toLowerCase()));if(!el.hidden)n++}pick("count").textContent=n+" 题"}
document.querySelector("nav").addEventListener("input",filterRows);
</script></html>''')
(out/'compare.html').write_text(''.join(doc),encoding='utf-8')
