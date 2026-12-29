"""Exercise the opt-in reader against synthetic documents and injected local responses."""
import pytest
from fastapi.testclient import TestClient

from courseqa import local_reader
from courseqa.corpus import Chunk
from courseqa.evidence_checks import check_claim, subquestions
from courseqa.evidence_demo import build
from courseqa.evidence_reader import Trace, answer_checked, code_blocks, locate
from courseqa.grounding import Excerpt


def responses(monkeypatch, *values):
    events = []
    replies = iter(values)

    def request(port, path, data, timeout):
        events.append(data)
        value = next(replies)
        if isinstance(value, Exception):
            raise value
        return {"model":"chat", "choices":[{"finish_reason":"stop","message":{"content":value}}]}

    monkeypatch.setattr(local_reader, "request", request)
    return events


def ask(*chunks, q="颜色是什么？"):
    return answer_checked(q, {c.chunk_id:c for c in chunks}, (12345, "chat"))


A = Chunk("alpha.md", "Palette", 7, 7, "Sky is blue. Coal is black.")
B = Chunk("beta.md", "Shapes", 22, 22, "The wheel is round.")
CODE = Chunk("example.md", "Sample", 8, 12, "```python\ndef show(item):\n    return item\n```\n")


@pytest.mark.parametrize("question,answer,quote,expected", [
    ("哪些错误可处理？","应扩大捕获范围","Catch a specific error.","reversed_scope"),
    ("范围？","不应放宽范围。","Use a narrow scope.",None),
    ("which exceptions?","Catch all exceptions.","Use a narrow handler.","reversed_scope"),
    ("运算顺序？","左侧优先","The symbols express union.","missing_relation"),
    ("优先级如何？","较高","Has higher precedence.",None),
    ("有没有标签跳转？","有。","Use jump.","missing_relation"),
    ("哪些方法？","需要 __iter__。","Objects need a method.","unknown_identifier"),
    ("有多少？","20","The number is 2.","unsupported_number"),
    ("给个例子","答案。B|另一个","Any example","invalid_format"),
])
def test_safety_checks(question,answer,quote,expected):
    assert check_claim(question,answer,quote)==expected


@pytest.mark.parametrize("text,expected", [
    ("A 是什么？B 是什么？", ["A 是什么？","B 是什么？"]),
    ('"?" 后面是什么？`a;b` 能用吗？', ['"?" 后面是什么？','`a;b` 能用吗？']),
    ("分别说明甲，乙。",["分别说明甲，乙。"]),
    ("甲和乙各在何时开始？",["甲在何时开始？","乙在何时开始？"]),
    ("展示语句，顺便说明条件。",["展示语句","顺便说明条件。"]),
    ("甲？乙？丙？丁？戊？",[]),
])
def test_question_boundaries(text,expected):
    assert subquestions(text)==expected


def test_same_line_two_claims_one_quote(monkeypatch):
    responses(monkeypatch,"A|蓝色。","1","A|黑色。","1")
    result=ask(A,q="天空是什么颜色？煤是什么颜色？")
    assert not result.refused and result.citations==[A.chunk_id]
    assert result.answer==A.text==result.evidence.quote
    assert [p.explanation for p in result.claims]==["蓝色。","黑色。"]
    assert all(c.evidence.start_line==7 for c in result.claims)


def test_multiple_sources_bound_to_subquestions(monkeypatch):
    calls=responses(monkeypatch,"A|蓝色。","1","B|圆的。","1")
    r=ask(A,B,q="天空是什么颜色？轮子是什么形状？")
    assert not r.refused and r.evidence is None and "evidence" not in r.model_dump(exclude_unset=True)
    assert r.citations==[A.chunk_id,B.chunk_id]
    assert [p.evidence.start_line for p in r.claims]==[7,22]
    assert r.answer==A.text+"\n"+B.text
    assert len(calls)==4
    assert all(x["temperature"]==0 and x["seed"]==137 for x in calls)


@pytest.mark.parametrize("failure,reason", [
    ("0","insufficient"), ("Z|编造。","insufficient"), ("B|0|编造。","insufficient"),
    (TimeoutError("private text"),"model_error")
])
def test_partial_success_never_escapes(monkeypatch,failure,reason):
    responses(monkeypatch,"A|蓝色。","1",failure)
    part=ask(A,B,q="天空是什么颜色？轮子是什么材质？")
    assert part.refused and part.reason==reason
    assert part.citations==[] and part.answer is None
    assert part.evidence is part.claims is part.explanation is None
    assert "private" not in part.model_dump_json()


def test_relation_check_precedes_model(monkeypatch):
    calls=responses(monkeypatch,"A|优先级较高。","1")
    assert ask(A,q="优先级如何？").refused
    assert len(calls)==1


def test_recheck_after_translation(monkeypatch):
    c=Chunk("manual.md",None,1,1,"Use a narrow range.")
    responses(monkeypatch,"A|Use a narrow range.","1","要尽量放宽范围。","1")
    t=Trace()
    part=answer_checked("范围如何选择？",{c.chunk_id:c},(12345,"chat"),t)
    assert part.refused and t.decisions[-1]["stage"]=="reversed_scope"


def test_code_block_preserves_source_and_indentation(monkeypatch):
    responses(monkeypatch,"A|item","1")
    r=ask(CODE,q="show 代码返回哪个变量？")
    assert not r.refused
    assert r.answer=="def show(item):\n    return item"
    assert r.evidence.start_line==9 and r.evidence.end_line==10
    assert r.evidence.quote==r.answer


@pytest.mark.parametrize("source", ["~~~python\nsecret()", "```python\nx\n~~~", "~~~\n"+"a"*481+"\n~~~"])
def test_unusable_code_block_is_omitted(source):
    assert not list(code_blocks([Excerpt("x",source)]))


def test_ambiguous_or_partial_span_rejected():
    c=Chunk("t.md",None,3,5,"one\ntwo\none")
    assert locate(c,"one") is None
    assert locate(c,"wo") is None
    assert locate(c,"two").start_line==4


def test_no_model_if_no_evidence_or_too_many_questions(monkeypatch):
    calls=responses(monkeypatch)
    assert ask().reason=="no_hits"
    assert ask(A,q="1?2?3?4?5?").refused
    assert not calls


def test_align_only_an_exact_unique_text(monkeypatch):
    responses(monkeypatch,"A|The wheel is round.","1","轮子是圆的。","1")
    part=ask(A,B,q="轮子形状？")
    assert part.evidence.source=="beta.md"


def test_http_model_error_isolated_and_original_route_available(tmp_path,monkeypatch):
    responses(monkeypatch,TimeoutError("not for the client"),"A|列表","1")
    with TestClient(build(tmp_path,(12001,"embed"),(12002,"chat"))) as client:
        assert client.get("/").status_code==200
        assert "/answer/evidence" in client.get("/evidence").text
        payload={"questions":["列表是什么？","列表是什么？"],"mode":"keyword"}
        result=client.post("/answer/evidence",json=payload)
        assert result.status_code==200
        a,b=result.json()["parts"]
        assert a["reason"]=="model_error" and not a["citations"] and "claims" not in a
        assert "not for the client" not in result.text
        assert not b["refused"] and b["claims"][0]["chunk_id"] in {h["chunk_id"] for h in b["candidates"]}
        assert client.post("/answer/evidence",json={"questions":[]}).status_code==422
        assert client.post("/answer",json={"questions":[]}).status_code==422
