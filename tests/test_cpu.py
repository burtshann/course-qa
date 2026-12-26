"""Fast offline safety/compatibility tests. They never start a model or call a provider."""
import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from courseqa import local_reader, local_vectors, runtime
from courseqa.api import create_app
from courseqa.corpus import Chunk
from courseqa.grounding import Excerpt
from courseqa.local_reader import Reader
from courseqa.local_vectors import LocalEmbeddings, identity
from courseqa.pipeline import RetrievalConfig
from courseqa.zh import chinese_terms

A = Chunk("a.md", "T", 2, 3, "Use set() for an empty set.")
B = Chunk("b.md", "T", 2, 3, "Other text")
ONE = [1.0] + [0.0] * 1023


def test_segmentation_handles_english_numbers_and_chinese():
    tokens = list(chinese_terms("Python中可变默认参数和集合交集123"))
    assert {"python","可变","默认参数","default","集合","intersection","123"} <= set(tokens)
    assert "熊猫" in set(chinese_terms("熊猫便利店"))


def test_cache_reload_and_invalidation(tmp_path, monkeypatch):
    embed = LocalEmbeddings((11888, "mock"), tmp_path)
    calls = []
    def fake(text):
        calls.append(text)
        return ONE
    monkeypatch.setattr(embed, "_one", fake)
    embed.build_index((A, B))
    embed.build_index((A, B))
    assert embed.cache_info["hit"] and len(calls) == 2
    embed.build_index((replace(A, text="changed"), B))
    assert not embed.cache_info["hit"] and len(calls) == 4
    embed.build_index((B, A))
    assert len(calls) == 6
    embed.version = ("other model", "other hash", "other revision")
    embed.build_index((A, B))
    assert len(calls) == 8
    assert identity((A,),embed.version) != identity((replace(A,start_line=1),),embed.version)
    cache = tmp_path / (embed.cache_info["key"] + ".json")
    data = json.loads(cache.read_text())
    data["vectors"][0][0] = -1
    cache.write_text(json.dumps(data))
    index = embed.build_index((A, B))
    assert len(calls) == 10 and index.vectors[0][0] == 1
    cache.write_text("{")
    embed.build_index((A,B))
    assert len(calls) == 12


@pytest.mark.parametrize("model,vect", [("bad",ONE), ("mock",[1,2]), ("mock",[])])
def test_malformed_or_wrong_model_cannot_build_cache(tmp_path,monkeypatch,model,vect):
    monkeypatch.setattr(local_vectors,"request",lambda *a:{"model":model,
        "data":[{"index":0,"embedding":vect}]})
    with pytest.raises(ValueError):
        LocalEmbeddings((11888,"mock"),tmp_path).build_index((A,))
    assert not list(tmp_path.glob("*.json"))


def test_loopback_only_no_proxy_or_redirect(monkeypatch):
    class Refuse:
        def __init__(self, host, port, **kw):
            assert host == "127.0.0.1" and port == 12345
        def request(self,method,path,body,headers):
            assert path == "/v1/embeddings" and method == "POST"
            assert headers["Authorization"].startswith("Bearer ")
        def getresponse(self):
            return type("Response",(),{"status":302})()
        def close(self):
            pass
    monkeypatch.setenv("HTTP_PROXY","http://example.invalid")
    monkeypatch.setattr(runtime,"HTTPConnection", Refuse)
    with pytest.raises(RuntimeError):
        runtime.request(12345, "/v1/embeddings", {})
    with pytest.raises(ValueError):
        runtime.request("https://example.invalid", "/v1/embeddings", {})


def completion(value, finish="stop", alias="local"):
    return {"model":alias, "choices":[{"finish_reason":finish, "message":{"content":value}}]}


def test_reader_positive_quote_and_separate_check(monkeypatch):
    calls = []
    def infer(port,path,body,timeout):
        calls.append(body)
        assert path == "/v1/chat/completions" and body["max_tokens"] <= 80
        return completion("A|使用 set()。" if len(calls) == 1 else "1")
    monkeypatch.setattr(local_reader, "request", infer)
    api = create_app(tokenizer=chinese_terms, reader_factory=lambda:Reader((12345,"local")))
    with TestClient(api) as c:
        part, = c.post("/answer",json={"questions":["如何创建空集合？"]}).json()["parts"]
    assert len(calls) == 2
    assert part["explanation"] == "使用 set()。" and part["answer"] == part["evidence"]["quote"]
    assert part["evidence"]["start_line"] == 26
    assert part["citations"][0] in [h["chunk_id"] for h in part["candidates"]]


@pytest.mark.parametrize("fault", [TimeoutError, ValueError, "wrong", "cut", "forged", "veto", "truthy"])
def test_chat_fault_refuses_and_does_not_affect_next_question(monkeypatch,fault):
    def infer(port,path,body,timeout):
        q = body["messages"][1]["content"]
        if "失败" in q:
            if isinstance(fault,type):
                raise fault("sensitive payload")
            if fault == "wrong": return completion("A|x",alias="remote")
            if fault == "cut": return completion("A|x",finish="length")
            if fault == "forged": return completion("Z|x")
            if body["max_tokens"] == 3: return completion("yes" if fault == "truthy" else "0")
        return completion("1" if body["max_tokens"] == 3 else "A|示例")
    monkeypatch.setattr(local_reader, "request", infer)
    api = create_app(tokenizer=chinese_terms,reader_factory=lambda:Reader((12222,"local")))
    with TestClient(api) as c:
        result = c.post("/answer",json={"questions":["空集合失败","空集合"]})
    assert "sensitive payload" not in result.text
    x,y=result.json()["parts"]
    assert x["refused"] and not x["citations"] and "explanation" not in x
    assert not y["refused"]


def test_embedding_timeout_never_silently_switches_modes(tmp_path,monkeypatch):
    def timeout(*args,**kwargs): raise TimeoutError()
    monkeypatch.setattr(local_vectors, "request", timeout)
    monkeypatch.setattr(local_reader, "request",lambda *a:pytest.fail("chat attempted"))
    app=create_app(embeddings=LocalEmbeddings((12222,"local"),tmp_path),
                   tokenizer=chinese_terms,config=RetrievalConfig(mode="hybrid"),
                   reader_factory=lambda:Reader((12223,"local")))
    with TestClient(app) as c:
        part,=c.post("/answer",json={"questions":["如何创建空集合？"]}).json()["parts"]
        assert part["refused"] and part["reason"]=="retrieval_error"
        assert c.post("/search",json={"query":"空集合"}).status_code==503
        assert c.post("/search",json={"query":"空集合","mode":"keyword"}).json()["hits"]


def test_frozen_set_is_separate_and_sources_exist():
    from courseqa.api import COURSE_NOTES
    from pathlib import Path
    path = Path(__file__).parents[1]/"evaluation"
    items = json.loads((path/"zh40.json").read_text(encoding="utf8"))
    prior = {c["question"] for name in ("questions","evidence_boundary_cases")
             for c in json.loads((path/f"{name}.json").read_text(encoding="utf8"))}
    assert len({c["q"] for c in items} - prior) == len({c["id"] for c in items}) == 40
    for case in items:
        if case["source"]:
            line = (COURSE_NOTES/case["source"]).read_text(encoding="utf8").splitlines()[case["line"]-1]
            assert line and not line.startswith("#")


@pytest.mark.parametrize("q,quote,expected", [
    ("浅拷贝和深拷贝的区别是什么？", "This is a shallow copy.", False),
    ("浅拷贝和深拷贝的区别是什么？", "A deep copy differs from a shallow copy.", True),
    ("append 和 extend 有什么区别？", "append(value) adds one item.", False),
    ("普通除法结果是多少，除数为零又该捕获什么异常？", "7 / 2 gives 3.5.", False),
    ("请问列表是什么？再讲讲生成器。", "Lists are mutable.", False),
    ("求两个集合的交集与并集，分别用哪个操作符？", "Use & and |.", True),
])
def test_post_review_coverage(q,quote,expected):
    from courseqa.coverage import complete
    assert complete(q,quote) is expected


@pytest.mark.parametrize("translation,decision,expected", [
    ("原字符串不会改变。", "1", True),
    ("原字符串会改变。", "0", False),
    ("Untranslated sentence.", "1", False),
])
def test_translation_requires_new_support_check(monkeypatch,translation,decision,expected):
    from courseqa.coverage import DemoReader
    reader = DemoReader((12223,"local"))
    reader.explanation = "No, the original string remains unchanged."
    replies = iter(["1",translation,decision])
    monkeypatch.setattr(reader,"call",lambda *a:next(replies))
    quote = "They leave the original string intact."
    assert reader.verify("会改变原字符串吗？",quote,Excerpt("a",quote)) is expected


def test_no_network_on_checked_cache_for_original_corpus(tmp_path,monkeypatch):
    from courseqa.corpus import load_chunks
    from courseqa.api import COURSE_NOTES
    provider = LocalEmbeddings((12345,"test"),tmp_path)
    monkeypatch.setattr(provider,"_one",lambda text:ONE)
    corpus = load_chunks(COURSE_NOTES)
    provider.build_index(corpus)
    fresh = LocalEmbeddings((12345,"test"),tmp_path)
    monkeypatch.setattr(fresh,"_one",lambda text:pytest.fail("cache miss"))
    assert fresh.build_index(corpus).chunks == corpus
    assert fresh.cache_info["hit"]


@pytest.mark.parametrize("demo,refused", [(False, False), (True, True)])
def test_benchmark_policy_matches_requested_reader(tmp_path, monkeypatch, demo, refused):
    from contextlib import nullcontext
    from courseqa.api import COURSE_NOTES
    from courseqa.corpus import load_chunks
    from courseqa.local_vectors import fingerprint
    from evaluation import zh_run
    chunks = load_chunks(COURSE_NOTES)
    chunk = next(c for c in chunks if "shallow copy" in c.text.lower())
    key = fingerprint(identity(chunks, runtime.MODELS["embed"]))
    zh_run.save(tmp_path/"retrieval.json", {
        "stats": {"cases_sha256": runtime.digest(zh_run.CASES), "cache": {"key": key}},
        "rows": [{"q":"浅拷贝和深拷贝的区别是什么？", "hits":[[chunk.chunk_id, 1.0]],
                  "mode":"hybrid", "id":"probe"}]})
    monkeypatch.setattr(zh_run, "worker", lambda *args:nullcontext((12345,"local")))
    replies = iter(["A|浅拷贝。", "1"])
    monkeypatch.setattr(local_reader, "request", lambda *args,**kw:completion(next(replies)))
    zh_run.generation(tmp_path,tmp_path,demo)
    assert zh_run.read(tmp_path/"answers.jsonl")["part"]["refused"] is refused
    assert zh_run.read(tmp_path/"generation.json")["policy"] == ("demo" if demo else "baseline")
