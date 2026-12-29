"""Run from the root of the pinned CourseQA checkout, with a fresh output directory."""
import argparse
import os
import subprocess
import sys
import time
import json
import random
import platform
import datetime
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
LOCK = '158c954d4235d2a8a1918750729c7be0cf7f599f28751d31cdd7dc4b0562d371'
LINUX = '83e9fb9dc312deff07f9fc13b8d1d1bba6c0f4831e0120f48ce020832ab2b006'
ARCHIVE = '20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83'
MODES = ('keyword', 'vector', 'hybrid')
sys.path.insert(0, str(ROOT))
from courseqa import runtime as rt
from courseqa.runtime import digest
from courseqa.corpus import load_chunks
from courseqa.pipeline import Retriever, RetrievalConfig
from courseqa.zh import chinese_terms
from courseqa.local_vectors import LocalEmbeddings


def require(test, reason):
    if not test:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_bytes((json.dumps(data, ensure_ascii=False, indent=2)+'\n').encode())


def check():
    path = HERE/'lock.json'
    require(digest(path) == LOCK, 'lock drift')
    lock = read(path)
    for key, folder in [('source', ROOT), ('inputs', HERE)]:
        for name, sha in lock[key].items():
            require(digest(folder/name) == sha, name)
    chunks = load_chunks(ROOT/'course_notes')
    require({c.source for c in chunks} == {Path(n).name for n in lock['source'] if n.endswith('.md')}, 'extra notes')
    return chunks


def now():
    return datetime.datetime.now(datetime.UTC).isoformat()


@contextmanager
def worker(home, kind, stats, out):
    if os.name == 'nt':
        with rt.worker(home, kind, stats) as endpoint:
            yield endpoint
        return
    # Same flags as courseqa.runtime.worker. Linux build and process lifecycle only.
    exe = home/'llama-b13368'/'llama-server'
    file, sha, rev = rt.MODELS[kind]
    require(digest(exe) == LINUX and digest(home/file) == sha, 'bad engine or model')
    port = rt.free_port()
    alias = kind+'-'+sha[:16]
    embed = kind == 'embed'
    extra = (['--embedding', '--pooling', 'last', '--embd-normalize', '2'] if embed
             else ['--reasoning', 'off', '--jinja', '--cache-ram', '0'])
    flags = ['--offline','--no-webui','-ngl','0','-np','1','-t','8','-tb','8',
             '--threads-http','2','-c','512' if embed else '1536','-b','512','-ub','512',
             '--no-context-shift','--alias',alias,*extra]
    env = {k:v for k,v in os.environ.items() if not k.startswith(('LLAMA_','HF_','OPENAI_','GGML_','LD_'))}
    env.update(HF_HUB_OFFLINE='1', LLAMA_API_KEY=rt._TOKEN)
    with (out/(kind+'.log')).open('wb') as log:
        t = time.perf_counter()
        p = subprocess.Popen([str(exe),'-m',str(home/file),'--host',rt.HOST,'--port',str(port),*flags],
                             cwd=exe.parent, env=env, stdout=log, stderr=log)
        try:
            while time.perf_counter()-t < 100:
                require(p.poll() is None, 'see '+kind+'.log')
                try:
                    if rt.request(port,'/health',timeout=2).get('status') == 'ok':
                        break
                except (OSError, RuntimeError):
                    pass
                time.sleep(.15)
            else:
                raise TimeoutError(kind)
            require(rt.request(port,'/v1/models')['data'][0]['id']==alias, 'identity')
            stats[kind] = dict(file=file, sha256=sha, revision=rev, build=rt.BUILD,
                               linux_exe_sha256=LINUX, flags=flags, startup_s=time.perf_counter()-t)
            yield port, alias
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def prepare(home):
    from courseqa.prepare_cpu import fetch, prepare as windows
    if os.name == 'nt':
        return windows(home)
    import tarfile
    home.mkdir(exist_ok=True,parents=True)
    archive = home/'linux.tar.gz'
    fetch('https://github.com/ggml-org/llama.cpp/releases/download/b13368/llama-b13368-bin-ubuntu-x64.tar.gz',
          archive, ARCHIVE)
    if not (home/'llama-b13368').exists():
        with tarfile.open(archive) as tar:
            tar.extractall(home, filter='data')
    for role, (name, sha, rev) in rt.MODELS.items():
        repo = 'Qwen3-4B-GGUF' if role=='chat' else 'Qwen3-Embedding-0.6B-GGUF'
        fetch(f'https://huggingface.co/Qwen/{repo}/resolve/{rev}/{name}',home/name,sha)


def plan():
    queries = read(HERE/'queries.json')
    random.Random(137).shuffle(queries)
    return [{**q,'mode':m} for i,q in enumerate(queries) for m in MODES[i%3:]+MODES[:i%3]]


def run(home, out, bm25_only=False, retrieval_only=False):
    chunks = check()
    out.mkdir(parents=True)
    stats = dict(lock=LOCK, start=now(), python=sys.version, platform=platform.platform(),
                 config=vars(RetrievalConfig()), script=digest(Path(__file__)))
    rows = []
    def retrieve(provider):
        index = Retriever(chunks, provider, RetrievalConfig(), chinese_terms)
        if provider:
            t = time.perf_counter()
            index.vector._index = provider.build_index(chunks)
            stats.update(index_ms=(time.perf_counter()-t)*1000,cache=provider.cache_info)
        for query in plan():
            mode = query['mode']
            if bm25_only and mode != 'keyword':
                continue
            t = time.perf_counter_ns()
            hits = index.search(query['q'],mode=mode,limit=5,for_answer=True)
            elapsed = (time.perf_counter_ns()-t)/1e6
            rows.append(dict(**query,retrieval_ms=elapsed,hits=[[h.chunk.chunk_id,h.score] for h in hits]))
            if len(rows)%15==0:
                print(now(),'retrieved',len(rows),flush=True)
    if bm25_only:
        retrieve(None)
    else:
        with worker(home,'embed',stats,out) as endpoint:
            retrieve(LocalEmbeddings(endpoint,out/'index'))
    stats['end']=now()
    save(out/'retrieval.json',dict(stats=stats,rows=rows))
    if not bm25_only and not retrieval_only:
        generate(home,out)


def generate(home,out):
    from courseqa.api import answer_part
    from courseqa.coverage import DemoReader
    chunks = {c.chunk_id:c for c in check()}
    data = read(out/'retrieval.json')
    require(data['stats']['lock']==LOCK and
            [{k:r[k] for k in ('id','q','mode')} for r in data['rows']]==plan(), 'incomplete run')
    stats = dict(start=now(),retrieval_sha256=digest(out/'retrieval.json'),script=digest(Path(__file__)))
    with worker(home,'chat',stats,out) as chat, (out/'answers.jsonl').open('xb') as log:
        for i,row in enumerate(data['rows'],1):
            reader = DemoReader(chat)
            selected = {key:chunks[key] for key,_ in row['hits']}
            start = time.perf_counter_ns()
            part = answer_part(row['q'],selected,reader.propose,reader.verify,reader)
            elapsed = (time.perf_counter_ns()-start)/1e6
            rec = dict(**row,answer_ms=elapsed,calls=reader.calls,part=part.model_dump(exclude_unset=True))
            log.write((json.dumps(rec,ensure_ascii=False)+'\n').encode())
            log.flush()
            print(now(),i,row['id'],row['mode'],round(elapsed),part.reason,flush=True)
    stats.update(end=now(), answers_sha256=digest(out/'answers.jsonl'))
    save(out/'generation.json',stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage',choices=['prepare','check','bm25','retrieve','generate','both'])
    p.add_argument('--home',type=Path,default=ROOT/'models')
    p.add_argument('--out',type=Path,default=HERE/'fresh')
    a = p.parse_args()
    home = a.home.resolve()
    if a.stage=='prepare':
        prepare(home)
    elif a.stage=='check':
        print(len(check()),'chunks',LOCK)
    elif a.stage=='generate':
        generate(home,a.out)
    else:
        run(home,a.out,a.stage=='bm25',a.stage=='retrieve')
