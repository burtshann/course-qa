"""Exercise attribution, ambiguity and the unchanged veto on new structural facts."""
import pytest

from courseqa import local_reader
from courseqa.corpus import Chunk
from courseqa.evidence_facts import Unresolved, project
from courseqa.evidence_scope import answer_for_demo
from courseqa.grounding import Proposal


def line(text):
    return Proposal(text.replace("~", chr(96)), "note")


COUNT = "断言中 grid 的第二个内层列表有几个整数？"
BLOCK = "grid = [[3], [7]]\nassert grid == [[3], [7, 8]]"
MEMBERS = "set([6, 4, 6, 5]) 中有多少元素？"
ENUM = line("~set([6,4,6,5])~ contains ~4~, ~5~, and ~6~.")
COND = "x or z 中，左操作数是真值时还会对右侧求值吗？"
LOGIC = line("The expression x or z evaluates z only if x is falsey.")
EXPR = line("For example, ~8 // 3~ gives ~2~, and ~-8 // 3~ gives ~-3~.")
ARG = "异常处理示例中将哪个变量传入 parse？"
CALL = line("Wrap ~parse(item)~ in ~try~ and catch ~TypeError~.")
CONVERT = 'int("3.4") 与 int("15") 哪个无法解析为整数？'
VALUES = line('~int("15")~ converts a numeric string to an integer. ~int("3.4")~ raises ~ValueError~.')


def test_count_grounded_in_assertion_only():
    fact = project(COUNT, [line(BLOCK)], [])
    assert fact.value == "2" and fact.source == line(BLOCK.splitlines()[-1])
    assert "[7, 8]" in fact.verification_text()
    assert project(COUNT, [line(BLOCK)], [], line(BLOCK)).source == line(BLOCK)


@pytest.mark.parametrize("code", [
    BLOCK + "\nassert grid == [[3], [9]]", BLOCK + "\n" + BLOCK,
    BLOCK + "; print(grid)", BLOCK.replace("7, 8", "True, 8"),
    BLOCK.replace("[3]", "*parts"), BLOCK.replace("7, 8", "x, 8"),
    BLOCK.replace("grid", "other"), BLOCK.replace("7, 8", "7, *xs"),
])
def test_invalid_or_uncertain_assertions(code):
    with pytest.raises(Unresolved):
        project(COUNT, [line(code)], [])


@pytest.mark.parametrize("q", [
    COUNT.replace("第二", "第三"), COUNT.replace("整数", "字符串"),
    COUNT.replace("整数", "不同的整数"), COUNT.replace("grid", "grid 和 table"),
    COUNT.replace("整数", "整数并解释为什么"),
])
def test_reject_wrong_object_or_unsupported_request(q):
    with pytest.raises(Unresolved):
        project(q, [line(BLOCK)], [])


def test_count_enumeration_not_input_length():
    f = project(MEMBERS, [], [ENUM])
    assert f.value == "3" and "4、5、6" in f.verification_text()
    assert project("set([6,4,6,5]) 在讲义中去重后有几个不同成员？", [], [ENUM]) == f


def test_explicit_left_name_keeps_original_verification():
    fact = project(COND.replace("左操作数", "x"), [], [LOGIC])
    assert fact.verification_text() == fact.value


@pytest.mark.parametrize("tail", [
    "~4~, ~5~", "~4~, ~5~, and others", "~4~ and ~4~", "~4~ or ~5~", "~4~ and ~5~",
    "~4~ and ~5~ if enabled", "only integers", "~4~ through ~6~",
])
def test_no_open_or_ambiguous_enumeration(tail):
    with pytest.raises(Unresolved):
        project(MEMBERS, [], [line("~set([6,4,6,5])~ contains " + tail + ".")])


@pytest.mark.parametrize("q", [
    MEMBERS.replace("4,", "7,"), MEMBERS.replace("多少", "多少奇数"),
    MEMBERS.replace("set", "reset"), MEMBERS.replace("多少", "多少个负数"),
    MEMBERS.replace("6, 4", "6 4"), MEMBERS.replace("元素", "元素以及原因"),
])
def test_member_expression_and_constraints_must_match(q):
    with pytest.raises(Unresolved):
        project(q, [], [ENUM])


@pytest.mark.parametrize(("q", "src", "value"), [
    ("-8//3 的结果是多少？", EXPR, "-3"), ("8 // 3 等于几？", EXPR, "2"),
    ("xs | ys 表示的是什么运算？", line("~xs | ys~ computes their union."), "xs | ys 计算的是并集。"),
    (ARG, CALL, "item"), (CONVERT, VALUES, 'int("3.4") 不能解析为整数，会引发 ValueError。'),
])
def test_read_only_the_requested_predicate(q, src, value):
    assert project(q, [], [src]).value == value


@pytest.mark.parametrize(("q", "sources"), [
    ("-9 // 3 等于几？", [EXPR]),
    ("-8 // 3 等于几？", [EXPR, line("~-8 // 3~ gives ~8~.")]),
    ("-8 // 3 等于几？", [line("It is false that ~-8 // 3~ gives ~8~.")]),
    (CONVERT, [line('~int("3.4")~ raises ~ValueError~.')]),
    (CONVERT, [line(VALUES.answer.replace("15", "12"))]),
    ("x & y 是什么操作？", [line("~z & y~ computes their intersection.")]),
    (ARG, [line("Wrap ~parse(12)~ in ~try~ and catch ~TypeError~.")]),
    (ARG, [CALL, line("Wrap ~parse(a)~ in ~try~ and catch ~TypeError~.")]),
    (ARG, [line("Wrap ~parse(data.x)~ in ~try~ and catch ~TypeError~.")]),
])
def test_no_guess_from_incomplete_or_conflicting_text(q, sources):
    with pytest.raises(Unresolved):
        project(q, [], sources)


def test_distinct_predicates():
    assert project("x & y 的交集是新对象吗？", [], [line("~x & y~ computes their intersection.")]) is None
    assert project(COND.replace("真值", "假值"), [], [LOGIC]) is None
    with pytest.raises(Unresolved):
        project(COND.replace("求值", "求值并返回 x"), [], [LOGIC])


@pytest.mark.parametrize(("q", "note", "proof", "detail"), [
    (COUNT, line("~~~python\n" + BLOCK + "\n~~~"), BLOCK.splitlines()[-1], "[7, 8]"),
    (MEMBERS, ENUM, ENUM.answer, "4、5、6"),
    (COND, LOGIC, LOGIC.answer, "左操作数 x 为真值"),
    (ARG, CALL, CALL.answer, "item"),
    ("-8 // 3 等于几？", EXPR, EXPR.answer, "-3"),
    (CONVERT, VALUES, VALUES.answer, "ValueError"),
])
@pytest.mark.parametrize("veto", [True, False])
def test_original_question_verbatim_evidence_and_veto(monkeypatch, q, note, proof, detail, veto):
    calls = []

    def model(port, path, data, timeout):
        calls.append(data["messages"])
        return {"model": "demo", "choices": [{"message": {"content": "0" if veto else "1"},
                                               "finish_reason": "stop"}]}

    monkeypatch.setattr(local_reader, "request", model)
    c = Chunk("test.md", "Lesson", 1, len(note.answer.splitlines()), note.answer)
    answer = answer_for_demo(q, {c.chunk_id: c}, (9999, "demo"))
    messages, = calls
    assert messages[0]["content"] == local_reader.CHECK
    assert messages[1]["content"].startswith(f"引文：{proof}\n问题：{q}\n答案：")
    assert detail in messages[1]["content"].split("答案：")[-1]
    assert answer.refused == veto
    if veto:
        assert not answer.claims and not answer.citations and not answer.answer
    else:
        assert answer.evidence.quote == proof
