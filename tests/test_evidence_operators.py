"""Guard unsupported operator changes, positional references and RHS verification."""
import pytest

from courseqa import local_reader
from courseqa.corpus import Chunk
from courseqa.evidence_bindings import missing_operator_evidence, operator_subject
from courseqa.evidence_checks import check_claim
from courseqa.evidence_facts import project, ordinal, Unresolved
from courseqa.evidence_reader import answer_checked, Trace
from courseqa.grounding import Proposal


def note(s):
    return Proposal(s.replace("~", chr(96)), "s")


OPS = note("~red & blue~ computes their intersection and ~red | blue~ computes their union.")
XOR = note("~red ^ blue~ computes their symmetric difference.")
LOGIC = note("The expression seq and seq[3] evaluates the indexing operation only if seq is truthy.")
FIRST = "red | blue 表示什么集合运算？"


def ask(monkeypatch, question, sources, replies):
    payloads = []
    def model(port, path, data, timeout):
        payloads.append(data["messages"])
        return {"model": "demo", "choices": [{"message": {"content": replies[len(payloads)-1]},
                                               "finish_reason": "stop"}]}
    monkeypatch.setattr(local_reader, "request", model)
    chunks = [Chunk(f"{i}.md", "Read", 1, 1, p.answer) for i, p in enumerate(sources)]
    trace = Trace()
    part = answer_checked(question, {c.chunk_id:c for c in chunks}, (9999, "demo"), trace)
    assert len(payloads) == len(replies)
    assert all(p[0]["content"] == local_reader.CHECK for p in payloads)
    return part, trace.decisions, [p[-1]["content"] for p in payloads]


@pytest.mark.parametrize("followup", [
    "如果写成 red ^ blue 又表示哪种运算？", "那 red^blue 呢？", "把运算符换成 ^ 呢？",
    "如果写成 red - blue 又是什么意思？", "red + blue 是什么操作？", "red >> blue 呢？",
    "那 blue | red 表示什么？", "如果是 red & other 呢？", "red & blue | red 代表什么？",
    "red | blue 与 red ^ blue 有何区别？", "改成 'red ^ blue' 呢？", "换成 '^' 还一样吗？",
])
def test_missing_second_proof_cancels_the_whole_answer(monkeypatch, followup):
    part, trace, _ = ask(monkeypatch, FIRST + followup, [OPS], ["1"])
    assert [d["stage"] for d in trace] == ["accepted", "missing_operator_evidence"]
    assert part.refused and not part.answer and not part.citations and not part.claims


@pytest.mark.parametrize("op,meaning", [("^", "symmetric difference"), ("-", "difference")])
def test_a_new_operator_is_answerable_only_when_cited(monkeypatch, op, meaning):
    proof = note(f"~red {op} blue~ computes their {meaning}.")
    question = f"red {op} blue 是什么操作？"
    result, _, prompts = ask(monkeypatch, FIRST + question, [OPS, proof], ["1", "1"])
    assert not result.refused
    assert [c.evidence.quote for c in result.claims] == [OPS.answer, proof.answer]
    assert prompts[1].startswith(f"引文：{proof.answer}\n问题：{question}\n")
    assert result.claims[1].explanation.endswith("对称差集。" if op == "^" else "的是差集。")


@pytest.mark.parametrize("expr,meaning", [
    ("red ^ blue", "symmetric difference"), ("red - blue", "difference"),
    ("red | green", "union"), ("blue | red", "union"),
])
def test_conditional_with_changed_expression_searches_all_candidates(monkeypatch, expr, meaning):
    proof = note(f"~{expr}~ computes their {meaning}.")
    after = f"如果写成 {expr} 又表示哪种运算？"
    part, _, prompts = ask(monkeypatch, FIRST + after, [OPS, proof], ["1", "1"])
    assert not part.refused and [c.evidence.quote for c in part.claims] == [OPS.answer, proof.answer]
    assert prompts[1].startswith(f"引文：{proof.answer}\n问题：{after}\n")


def test_changed_operator_does_not_override_a_veto(monkeypatch):
    part, _, _ = ask(monkeypatch, FIRST + "若改成 red ^ blue 是什么运算？", [OPS, XOR], ["1", "0"])
    assert part.refused and not part.claims and not part.citations


@pytest.mark.parametrize("text", [
    "~red ^ blue~ does not compute their symmetric difference.",
    "~red ^ blue~ computes their symmetric difference only when enabled.",
    "~blue ^ red~ computes their symmetric difference.",
    "~red ^ green~ computes their symmetric difference.",
    "A symmetric difference exists. The expression is ~red ^ blue~.",
])
def test_unrelated_or_qualified_predicates_cannot_supply_a_definition(text):
    assert missing_operator_evidence("red ^ blue 是什么运算？", [OPS, note(text)])


def test_conflicting_predicates_or_veto_are_final(monkeypatch):
    q = "red ^ blue 是什么运算？"
    other = note("~red ^ blue~ computes their union.")
    assert missing_operator_evidence(q, [XOR, other])
    result, _, _ = ask(monkeypatch, FIRST + q, [OPS, XOR], ["1", "0"])
    assert result.refused and not result.claims and not result.citations


@pytest.mark.parametrize("q", [
    "red | blue 会直接复用 blue 吗？", "red | blue 是否新建集合？",
    "red | blue 的结果和 red 是同一个对象吗？",
])
def test_object_question_requires_its_own_predicate(monkeypatch, q):
    unrelated = note("~red & blue~ creates a new set.")
    part, trace, _ = ask(monkeypatch, FIRST + q, [OPS, unrelated], ["1"])
    assert part.refused and trace[-1]["stage"] == "missing_operator_evidence"
    assert check_claim(q, "没有复用。", OPS.answer) == "missing_relation"
    assert not missing_operator_evidence(q, [note("~red | blue~ creates a new set.")])


def test_definition_answer_cannot_append_an_unsupported_identity_claim():
    assert check_claim(FIRST, "并集。会新建一个集合。", OPS.answer) == "missing_relation"
    assert check_claim(FIRST, "The union creates a new set.", OPS.answer) == "missing_relation"


@pytest.mark.parametrize("answer", ["交集", "red & blue 表示并集", "不是并集", "并集或对称差集"])
def test_a_correct_heading_is_not_a_complete_claim(answer):
    assert check_claim(FIRST, answer, OPS.answer) == "missing_relation"


@pytest.mark.parametrize("q", [
    'parse("red | blue") 抛出什么异常？', "f-string 的精度是什么？", "7 // 3 是几？",
    'decode("^") 会引发什么错误？', "set([1, -2]) 有几个成员？",
])
def test_unrelated_punctuation(q):
    assert operator_subject(q) is None


@pytest.mark.parametrize("token,index", [("第 2 个",1), ("第\t二 个",1), ("第 1项",0), ("第  三  位",2)])
def test_integer_or_chinese_ordinal(token,index):
    assert ordinal(token) == index


def test_last_as_an_adverb_is_not_an_extra_position():
    src = note("assert records == [[7, 9], [10]]")
    for token in ("第一", "第 1 ", "第 一 "):
        f = project(f"断言里 records 的{token}个列表最后有几个整数？", [src], [])
        assert f.source == src and f.value == "2"


@pytest.mark.parametrize("place", [
    "第 0 个", "第 10 个", "第 1 2 个", "第 2 个与最后一个", "第一个或第 2 个", "第 4 个",
    "第 1.0 个", "第 -1 个", "第 1、2 个", "第一个和第十个", "第\n2 个",
])
def test_ambiguous_or_unsupported_ordinals_refuse(place):
    with pytest.raises(Unresolved):
        project(f"断言中 records 的{place}列表有几个整数？", [note("assert records == [[7], [8]]")], [])


@pytest.mark.parametrize("position", ["第二个", "第 2 个"])
@pytest.mark.parametrize("verdict", ["0", "1"])
def test_named_rhs_and_the_same_veto(monkeypatch, position, verdict):
    q = f"当 seq 为假值，seq and seq[3] 还需要计算{position}操作数吗？"
    result, _, messages = ask(monkeypatch, q, [LOGIC], [verdict])
    assert messages[0].startswith(f"引文：{LOGIC.answer}\n问题：{q}\n")
    assert "第二个操作数 seq[3]" in messages[0] and "seq 为假值" in messages[0]
    assert result.refused == (verdict == "0")
    if not result.refused:
        assert result.explanation == "不会。只有 seq 为真值时才会对 seq[3] 求值。"


@pytest.mark.parametrize("suffix", ["第 2 个操作数 seq[4]", "第二个操作数和第一个操作数", "第二个操作数并返回原对象"])
def test_second_operand_is_not_a_free_pass(suffix):
    with pytest.raises(Unresolved):
        project(f"当 seq 为假值，seq and seq[3] 会计算{suffix}吗？", [], [LOGIC])
