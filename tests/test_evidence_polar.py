"""A-not-A questions about short circuiting still need directional evidence."""
import pytest

from courseqa import local_reader
from courseqa.corpus import Chunk
from courseqa.evidence_facts import project, Unresolved
from courseqa.evidence_reader import answer_checked, Trace
from courseqa.evidence_relations import lacks_direction
from courseqa.grounding import Proposal


OR = Proposal("The expression ready or fallback evaluates fallback only if ready is falsey.", "x")
AND = Proposal("The expression xs and xs[3] evaluates the indexing operation only if xs is truthy.", "y")
Q = "当 ready 为真值时，ready or fallback 还"


@pytest.mark.parametrize("modal", ["会不会", "需不需", "需要不需要", "需不需要", "用不用", "要不要"])
def test_modal_is_one_positive_question(modal):
    fact = project(Q + modal + "计算 fallback？", [], [OR])
    assert fact.source == OR and fact.value == "不会。只有 ready 为假值时才会对 fallback 求值。"
    inverse = Q.replace("真值", "假值") + modal + "对 fallback 求值？"
    assert project(inverse, [], [OR]) is None
    assert lacks_direction(inverse, OR.answer)
    assert lacks_direction(inverse, OR.answer.replace("falsey", "available"))


@pytest.mark.parametrize("action", ["计算第二个操作数", "对 xs[3] 求值", "进行索引操作", "访问 xs[3]", "访问下标 3"])
def test_index_requires_correct_left_truth(action):
    fact = project("xs and xs[3] 左操作数为假值时要不要" + action + "？", [], [AND])
    assert fact.source == AND and fact.value == "不会。只有 xs 为真值时才会对 xs[3] 求值。"


@pytest.mark.parametrize("tail", [
    "不需要计算 fallback", "是否不计算 fallback", "需不需要不计算 fallback",
    "会不会跳过计算 fallback", "要不要略过对 fallback 求值", "需不需要计算 fallback 的长度",
    "要不要计算 fallback 并返回它", "是否无需计算 fallback", "用不用计算 fallback 或其他对象",
    "需不需要再问一遍要不要计算 fallback", "会不会计算 fallback 的相反数",
    "要不要计算 fallback 的对象身份", "要不要计算 fallback 并判断结果类型",
])
def test_negation_and_other_claims_are_not_removed(tail):
    with pytest.raises(Unresolved):
        project(Q + tail + "？", [], [OR])


@pytest.mark.parametrize("tail", ["计算 xs[4]", "访问 xs[30]", "访问下标 4", "计算第三个操作数", "计算返回值"])
def test_another_operand_or_result_is_not_supported(tail):
    q = "xs and xs[3] 在 xs 为假值时要不要" + tail + "？"
    assert lacks_direction(q, AND.answer)
    if "下标" in tail:
        with pytest.raises(Unresolved):
            project(q, [], [AND])
    else:
        assert project(q, [], [AND]) is None


@pytest.mark.parametrize("verdicts", [("0",), ("1", "0"), ("1", "1")])
def test_verifier_gets_the_original_subquestion_and_can_veto_either(monkeypatch, verdicts):
    prompts = []

    def verify(port, path, data, timeout):
        assert data["messages"][0]["content"] == local_reader.CHECK
        prompts.append(data["messages"][-1]["content"])
        return {"model": "demo", "choices": [{"message": {"content": verdicts[len(prompts)-1]},
                                               "finish_reason": "stop"}]}

    monkeypatch.setattr(local_reader, "request", verify)
    chunks = [Chunk(f"{i}.md", "Read", 1, 1, p.answer) for i, p in enumerate((OR, AND))]
    first = Q + "需不需要计算 fallback？"
    second = "xs and xs[3] 在 xs 为假值时要不要对 xs[3] 求值？"
    part = answer_checked(first + second, {c.chunk_id:c for c in chunks}, (9999, "demo"), Trace())
    assert len(prompts) == len(verdicts)
    for prompt, question, source in zip(prompts, (first, second), (OR, AND)):
        assert prompt.startswith(f"引文：{source.answer}\n问题：{question}\n")
    if "0" in verdicts:
        assert part.refused and not part.answer and not part.claims and not part.citations
    else:
        assert not part.refused and [c.evidence.quote for c in part.claims] == [OR.answer, AND.answer]
