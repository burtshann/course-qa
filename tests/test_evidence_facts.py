"""Semantic boundaries on synthetic examples. No frozen benchmark fixtures."""
import pytest

from courseqa import local_reader
from courseqa.corpus import Chunk
from courseqa.evidence_checks import check_claim, subquestions
from courseqa.evidence_facts import Unresolved, project
from courseqa.evidence_reader import answer_checked, focused_source
from courseqa.grounding import Proposal

FN = Proposal("def pack(label, records=False, limit=20):\n    return label", "s")
EXAMPLE = Proposal("For example, " + chr(96) + "list(step(2, 9))" + chr(96) +
                   " is " + chr(96) + "[12, 14, 16, 18]" + chr(96) + ".", "ex")
TICK = chr(96)


def quoted(text):
    return Proposal(text.replace("~", TICK), "t")


@pytest.mark.parametrize("question,value", [
    ("pack 代码里 records 默认值是什么？", "False"),
    ("pack 函数中 limit 的缺省值是什么？", "20"),
    ("pack 函数最后 return 哪个变量？", "label"),
    ("pack 有几个形参？", "3"),
])
def test_read_signature(question, value):
    assert project(question, [FN], []).value == value


@pytest.mark.parametrize("text", [
    "def pack(label):\n    return f(label)",
    "def pack(label):\n    if label:\n        return label\n    return other",
    "def pack(label):\n    return",
    "def pack(label):\n    return label.value",
    "def pack(...",
    "def unknown(label):\n    return label",
])
def test_no_guess_or_execution(text):
    with pytest.raises(Unresolved):
        project("pack 函数 return 哪个变量？", [Proposal(text, "src")], [])


@pytest.mark.parametrize("q", [
    "pack 函数 label 默认值是什么？",
    "wrap 函数 label 默认值是什么？",
    "pack 函数有几个形参以及它们的类型是什么？",
    "pack 函数有几个非零形参？",
])
def test_unsupported_signature_request(q):
    with pytest.raises(Unresolved):
        project(q, [FN], [])


def test_nonliteral_default_never_called(tmp_path):
    dst = tmp_path / "side-effect"
    code = f"def fake(save=open({str(dst)!r}, 'w')):\n    return save"
    with pytest.raises(Unresolved):
        project("fake 函数 save 默认值是什么？", [Proposal(code, "s")], [])
    assert not dst.exists()


def test_context_unique_declaration():
    q = "这个示例里函数返回哪个变量？"
    assert project(q, [FN], [], FN).value == "label"
    with pytest.raises(Unresolved):
        project(q, [FN], [], Proposal(FN.answer, "unrelated"))
    with pytest.raises(Unresolved):
        project("pack 函数 return 什么名字？", [FN, Proposal(FN.answer, "elsewhere")], [])


@pytest.mark.parametrize("q,src,value", [
    ("step(2,9) 展开后的列表有几项？", EXAMPLE, "4"),
    ("step(2,9) 展开后的列表最末一项是多少？", EXAMPLE, "18"),
    ("step(2,9) 展开后的列表第二项是多少？", EXAMPLE, "14"),
    ("box(a, b) 有几个参数位置？", quoted("Use ~box(a, b)~."), "2"),
    ("cache.fetch 第二个实参是什么？", quoted('~cache.fetch("x", 52)~'), "52"),
    ('切片 "alpha"[1:3] 有几个字符？', quoted('~"alpha"[1:3]~ gives ~"lp"~.'), "2"),
    ("set([8,8,9]) 有多少个不同成员？", quoted("~set([8,8,9])~ contains ~8~ and ~9~."), "2"),
    ("格式的小数点后紧接哪个数字？", quoted('Use ~f"{weight:.7f}"~.'), "7"),
    ("讲义写了几个返回字符串的方法？", quoted("Methods ~title()~ and ~upper()~ return strings."), "2"),
])
def test_explicit_examples(q, src, value):
    assert project(q, [], [src]).value == value


@pytest.mark.parametrize("q", [
    "step(2,9) 展开后的列表有几项大于15？",
    "step(2,9) 展开后的列表第六项是什么？",
    "step(2,9) 展开后的列表有几项，如何得到？",
    "nextstep(2,9) 展开后的列表有几项？",
    "step(4,7) 展开后的列表有几项？",
])
def test_no_unstated_list_operation(q):
    with pytest.raises(Unresolved):
        project(q, [], [EXAMPLE])


def test_count_not_equal_to_element():
    code = Proposal("assert table == [[5], [10, 12, 17, 18]]", "s")
    assert project("断言中 table 第二个列表有几个整数？", [code], []).value == "4"
    with pytest.raises(Unresolved):
        project("断言中 table 第三个列表有几个整数？", [code], [])


def test_different_format_cannot_supply_precision():
    with pytest.raises(Unresolved):
        project('格式 f"{size:.3f}" 的点号后数字？', [], [quoted('Example ~f"{size:.7f}"~.')])


@pytest.mark.parametrize("q,answer,quote", [
    ("结果和输入是同一个对象吗？", "会分配新的对象。", "The result is a set."),
    ("省略 size 时会读几行？", "一行。", "size is a parameter."),
    ("没有传 mode 时的行为？", "覆盖内容。", "Here we read some bytes."),
    ("返回什么？", "原对象以外的新对象", "A union is computed."),
])
def test_relation_must_be_in_quote(q, answer, quote):
    assert check_claim(q,answer,quote) == "missing_relation"


def test_no_relation_false_positive():
    assert check_claim("是否同一个对象？", "是同一个对象", "Both refer to the same object.") is None
    assert check_claim("省略 size 时呢？", "完整。", "By default size is unlimited.") is None


def test_anchor_and_qualifier():
    q = "u or v 什么时候会计算 v？"
    ref = quoted("~u or v~ evaluates v only if u is false.")
    assert focused_source(q,[ref, quoted("Unrelated.")]) == ref
    with pytest.raises(Unresolved):
        focused_source(q,[quoted("A or B.")])
    text = "讲义写了几个返回字符串的方法？只数明写的方法名。"
    assert subquestions(text) == [text]
    assert len(subquestions("有几个方法？只数明写的方法名。如何使用？")) > 1


@pytest.mark.parametrize("reply,accepted", [("1",True), ("0",False), ("invalid",False)])
def test_model_can_veto_static_fact(monkeypatch, reply, accepted):
    sent = []
    def fake(port,path,data,timeout):
        sent.append(data["messages"][-1]["content"])
        return {"model":"m", "choices":[{"message":{"content":reply}, "finish_reason":"stop"}]}
    monkeypatch.setattr(local_reader, "request", fake)
    fence = TICK * 3
    chunk = Chunk("x.md","Demo",3,6,fence+"python\n"+FN.answer+"\n"+fence)
    answer = answer_checked("pack 有几个形参？", {chunk.chunk_id:chunk}, (12345,"m"))
    assert len(sent) == 1 and FN.answer in sent[0] and "答案：3" in sent[0]
    assert answer.refused is not accepted
    if accepted:
        assert answer.explanation == "3" and answer.evidence.quote == FN.answer
    else:
        assert not answer.claims and not answer.citations
