"""Keep a short-circuit follow-up attached to its expression, never to a nearby alias."""
import pytest

from courseqa import local_reader
from courseqa.corpus import Chunk
from courseqa.evidence_checks import check_claim
from courseqa.evidence_reader import Trace, answer_checked, follows_claim


FIRST = "当 items 为假值时，items and items[2] 还需不需要对右项求值？"
RULE = "The expression items and items[2] evaluates the indexing operation only if items is truthy."
COPY = "Both names refer to the same list. Use backup.copy() to copy the outer list."
SECOND = "这时表达式返回的是原来的对象吗？"


def ask(monkeypatch, question, lines, replies):
    messages = []

    def reply(port, path, payload, timeout):
        messages.append(payload["messages"][-1]["content"])
        return {"model": "demo", "choices": [{"message": {"content": replies[len(messages)-1]},
                                               "finish_reason": "stop"}]}

    monkeypatch.setattr(local_reader, "request", reply)
    chunks = [Chunk(f"{i}.md", "Unit", 1, 1, text) for i, text in enumerate(lines)]
    trace = Trace()
    part = answer_checked(question, {c.chunk_id:c for c in chunks}, (9999, "demo"), trace)
    assert len(messages) == len(replies)
    assert all(d["stage"] != "model_error" for d in trace.decisions)
    return part, trace.decisions, messages


@pytest.mark.parametrize("followup", [
    SECOND, "那这时候，返回值是什么？", "这种情况下还会返回原对象吗？",
    "此时，是否返回同一个对象？", "所以结果是新对象吗？", "那会不会返回一个新列表？",
    "该表达式返回原对象吗？", "接着它会返回什么？", "那么，整个表达式的结果是什么？",
])
@pytest.mark.parametrize("together", [True, False])
def test_alias_does_not_establish_an_expression_result(monkeypatch, followup, together):
    lines = [RULE + " " + COPY] if together else [COPY, RULE]
    part, decisions, _ = ask(monkeypatch, FIRST + followup, lines, ["1"])
    assert [d["stage"] for d in decisions] == ["accepted", "ambiguous_source"]
    assert part.refused and not part.claims and not part.citations and not part.answer


@pytest.mark.parametrize("source", [
    "x or y returns x. A copy creates a new list.",
    "x or y returns x, while a copy creates a new list.",
    "x or y evaluates y only if x is falsey. x and y returns the same object.",
    "prefix or y returns the same object.",
])
def test_identity_cannot_come_from_a_separate_predicate(source):
    assert check_claim("x or y 返回的是同一对象吗？", "是。", source) == "missing_relation"


@pytest.mark.parametrize("verdict", ["0", "1"])
def test_matching_identity_proof_still_needs_verification(monkeypatch, verdict):
    proof = RULE + " items and items[2] returns the original object when items is falsey."
    part, _, calls = ask(monkeypatch, FIRST + SECOND, [COPY, proof], ["1", "A|返回原对象。", verdict])
    assert all("items and items[2] " + SECOND in t and COPY not in t for t in calls[1:])
    assert part.refused == (verdict == "0")
    if part.refused:
        assert not part.claims and not part.citations
    else:
        assert part.claims[-1].question == SECOND
        assert part.claims[-1].evidence.quote == proof


def test_switching_expressions_allows_the_second_source(monkeypatch):
    rule = "The expression ready or fallback evaluates fallback only if ready is falsey."
    followup = "这时 ready or fallback 在 ready 为真值时还要不要计算 fallback？"
    part, _, _ = ask(monkeypatch, FIRST + followup, [RULE, rule], ["1", "1"])
    assert not part.refused
    assert [c.evidence.quote for c in part.claims] == [RULE, rule]


@pytest.mark.parametrize("question", [
    "此时 backup.copy() 复制哪一层？", "这时集合 red | blue 表示什么？",
    "函数 finish() 返回什么？", "那此时 save() 的返回值呢？",
])
def test_new_subject_does_not_inherit_a_logical_expression(question):
    assert not follows_claim(question, FIRST)


@pytest.mark.parametrize("first,rule,condition", [
    ("当 a 为真值时，a or b 是否对 b 求值？", "a or b evaluates b only if a is falsey.", "a 为真值"),
    (FIRST, RULE, "items 为假值"),
    ("当左操作数为假值，items and items[2] 要不要计算第二个操作数？", RULE, "items 为假值"),
])
def test_verified_premise_survives_repeated_implicit_questions(monkeypatch, first, rule, condition):
    again = "这时还会计算右项吗？"
    third = "那此时要不要对右侧求值？"
    part, _, messages = ask(monkeypatch, first + again + third, [COPY, rule], ["1", "1", "1"])
    assert not part.refused
    assert [c.question for c in part.claims] == [first, again, third]
    assert all(c.evidence.quote == rule and c.explanation.startswith("不会。") for c in part.claims)
    assert all(condition in m and COPY not in m for m in messages[1:])
    target = "items[2]" if "items" in first else "b"
    assert "右项 " + target in messages[1] and "右侧 " + target in messages[2]


@pytest.mark.parametrize("second", ["这时左侧为真值就会计算右项吗？", "此时会访问下标 3 吗？"])
def test_premise_does_not_override_new_conditions_or_targets(monkeypatch, second):
    part, _, _ = ask(monkeypatch, FIRST + second, [COPY, RULE], ["1"])
    assert part.refused and not part.claims


def test_a_prerequisite_is_not_a_stated_condition(monkeypatch):
    q = "items and items[2] 计算右项的必要条件是什么？这时还会计算右项吗？"
    part, _, _ = ask(monkeypatch, q, [RULE], ["1"])
    assert part.refused and not part.claims
