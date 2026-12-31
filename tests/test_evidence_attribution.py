"""Adversarial neighbors, directional proof, and whole-answer refusal."""
import pytest

from courseqa import local_reader
from courseqa.corpus import Chunk
from courseqa.evidence_checks import check_claim
from courseqa.evidence_facts import project, Unresolved
from courseqa.evidence_reader import answer_checked, Trace
from courseqa.evidence_relations import lacks_direction
from courseqa.grounding import Proposal


def line(s):
    return Proposal(s.replace("~", chr(96)), "source")


OPS = line("With sets ~red~ and ~blue~, ~red & blue~ computes their intersection "
           "and ~red | blue~ computes their union.")
ERROR = line('~decode("A B")~ raises ~LookupError~.')
OTHER = line('~decode("AB")~ raises ~ValueError~.')
SCOPED = line('For example, wrap ~decode(word)~ in ~try~ and catch ~LookupError~.')
LOGIC = line("The expression x or y evaluates y only if x is falsey. "
             "The expression arg and arg[2] evaluates the indexing operation only if arg is truthy.")
SET = line("~set([5, 7, 5])~ contains ~5~ and ~7~.")
ERR_Q = 'decode("A B") 会引发哪种异常？'
OP_Q = "集合 red 和 blue 做 red | blue 得到的是哪种集合运算的结果？"


@pytest.mark.parametrize("q,src,value", [
    (ERR_Q, ERROR, "LookupError"), ("decode('AB') 抛出什么异常？", OTHER, "ValueError"),
    (OP_Q, OPS, "red | blue 计算的是并集。"),
    ("red&blue 又对应哪一种运算？", OPS, "red & blue 计算的是交集。"),
    ("示例把 decode(word) 放在哪个代码块中？", SCOPED, "try"),
    ("x or y 什么时候才会求值 y？", LOGIC, "对 y 求值的必要条件是 x 为假值。"),
    ("arg and arg[2] 何时才会访问下标？", LOGIC, "对 arg[2] 求值的必要条件是 arg 为真值。"),
    ("在示例中 set([5,7,5]) 里面有多少个不重复的元素？", SET, "2"),
    ("将 set([5,7,5]) 看作集合，该集合有几个不同成员？", SET, "2"),
    ("对于 set([5,7,5])，这个集合里有几项元素？", SET, "2"),
])
def test_unique_predicate_among_neighbors(q, src, value):
    f = project(q, [], [OTHER, SCOPED, LOGIC, OPS, SET, ERROR])
    assert f.source == src and f.value == value


@pytest.mark.parametrize("q,a,src", [
    (ERR_Q, "ValueError", OTHER), (ERR_Q, "LookupError", SCOPED),
    (ERR_Q, "ValueError", ERROR), (ERR_Q, "LookupError 和 ValueError", ERROR),
    ('decode("a b") 会引发什么异常？', "LookupError", ERROR),
    (OP_Q, "交集", OPS), (OP_Q, "并集", LOGIC), (OP_Q, "答：并集和交集", OPS),
    ("blue | red 表示哪种操作？", "并集", OPS),
])
def test_drafts_cannot_borrow_a_neighboring_predicate(q, a, src):
    assert check_claim(q, a, src.answer) == "missing_relation"


@pytest.mark.parametrize("q,lines", [
    (ERR_Q, [OTHER, SCOPED]), (ERR_Q, [ERROR, line('~decode("A B")~ raises ~KeyError~.')]),
    (ERR_Q, [line('It is false that ~decode("A B")~ raises ~LookupError~.')]),
    (ERR_Q, [line('~decode("A B")~ raises ~LookupError~ only if strict.')]),
    (OP_Q, [OPS, line("~red | blue~ computes their intersection.")]),
    (OP_Q, [line("~red & blue~ computes their intersection.")]),
    (OP_Q, [line("It is incorrect that ~red | blue~ computes their union.")]),
    ("示例把 decode(key) 放在哪个语句块？", [SCOPED]),
    ("x or y 什么时候才会检查 y 并返回对象？", [LOGIC]),
    ("x or y 在什么条件下才会检查 z？", [LOGIC]),
    ("arg and arg[2] 何时才会索引且一定成功？", [LOGIC]),
    ("把 set([5,7,5]) 当成集合看，其中有多少个元素大于 1？", [SET]),
    ("set([5,7,5]) 和 set([5,7,5]) 有多少个不同元素？", [SET]),
    ("将 set([5,7,5]) 看作集合，去掉 5 之后还有几个元素？", [SET]),
    ("对于 set([5,7,5])，有多少个元素，分别是什么？", [SET]),
])
def test_no_partial_or_conflicting_answer(q, lines):
    with pytest.raises(Unresolved):
        project(q, [], lines)


def ask(monkeypatch, q, decisions):
    calls = []
    iterator = iter(decisions)

    def model(port, path, data, timeout):
        calls.append(data["messages"])
        return {"model": "demo", "choices": [{"message": {"content": next(iterator)},
                                               "finish_reason": "stop"}]}

    monkeypatch.setattr(local_reader, "request", model)
    sources = [Chunk(f"{i}.md", "Note", 1, 1, s.answer) for i, s in
               enumerate((OTHER, LOGIC, SCOPED, OPS, ERROR))]
    trace = Trace()
    result = answer_checked(q, {s.chunk_id: s for s in sources}, (9999, "demo"), trace)
    assert all(m[0]["content"] == local_reader.CHECK for m in calls)
    assert len(calls) == len(decisions)
    return result, trace, [m[-1]["content"] for m in calls]


@pytest.mark.parametrize("veto", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
def test_verification_follows_the_claim_even_in_reverse_order(monkeypatch, veto, reverse):
    pairs = [(ERR_Q, ERROR.answer), (OP_Q, OPS.answer)]
    if reverse:
        pairs.reverse()
    result, _, sent = ask(monkeypatch, "".join(k for k, v in pairs), ["1", "0" if veto else "1"])
    for message, (question, quote) in zip(sent, pairs, strict=True):
        assert message.startswith(f"引文：{quote}\n问题：{question}\n答案：")
    if veto:
        assert result.refused and not result.claims and not result.citations and not result.answer
    else:
        assert [(c.question, c.evidence.quote) for c in result.claims] == pairs


@pytest.mark.parametrize("q", [
    "若 x 为假值，x or y 会求值 y 吗？",
    "在 arg and arg[2] 中，arg 为真值时会访问下标吗？",
    "在 x or y 中，左边是假值时会去求 y 的值吗？",
])
def test_no_model_fallback_for_unproven_converse(monkeypatch, q):
    result, trace, _ = ask(monkeypatch, q, [])
    assert result.refused and trace.decisions[0]["stage"] == "insufficient_direction"


@pytest.mark.parametrize("q", [
    "x 已经是真值时，x or y 还需要计算第二个操作数吗？",
    "arg 已经为假值时，arg and arg[2] 还要访问下标吗？",
])
def test_missing_prerequisite_excludes_evaluation(monkeypatch, q):
    result, _, _ = ask(monkeypatch, q, ["1"])
    assert result.explanation.startswith("不会。只有")


def test_separate_result_proof_remains_available():
    q = "x or y 返回哪个值？"
    assert not lacks_direction(q, LOGIC.answer + " x or y returns y if x is falsey.")
    assert lacks_direction(q, LOGIC.answer + " Another operation returns y.")
    mixed = LOGIC.answer + " x or y evaluates y only if x is truthy."
    assert lacks_direction("x or y 在 x 为真时一定求值 y 吗？", mixed)
