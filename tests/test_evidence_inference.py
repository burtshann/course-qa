"""Directional inference and direct sentence support with unrelated inputs."""
import pytest

from courseqa import local_reader
from courseqa.corpus import Chunk
from courseqa.evidence_facts import project, Unresolved
from courseqa.evidence_scope import answer_for_demo
from courseqa.grounding import Proposal

TEXT = ("The expression x or y evaluates y only if x is falsey. "
        "The expression buf and buf[2] evaluates the indexing operation only if buf is truthy.")
RULE = Proposal(TEXT, "logic")
NOTE = Proposal("Use " + chr(96) + "files.clone()" + chr(96) + " to copy the outer dictionary.", "layer")
OP = Proposal(f"{chr(96)}push(obj){chr(96)} inserts one element and returns {chr(96)}True{chr(96)}.", "methods")


@pytest.mark.parametrize("q", [
    "当 x 为真值时，x or y 是否对 y 求值？",
    "若左侧是真值，x or y 会计算右项吗？",
    "buf and buf[2] 在 buf 为假值时会执行索引操作吗？",
    "若 buf 为假值，buf and buf[2] 还会不会访问下标 2？",
])
def test_exclude_only_if_premise_absent(q):
    fact = project(q, [], [RULE])
    assert fact.source == RULE and fact.value.startswith("不会。只有")
    assert ("x 为假值" if " or " in q else "buf 为真值") in fact.value


def test_necessary_not_promoted_to_sufficient():
    assert project("当 x 为假值时，x or y 会计算 y 吗？", [], [RULE]) is None


@pytest.mark.parametrize("q", [
    "若 x 为真值，x or y 会跳过计算 y 吗？",
    "若 x 为真值，x or y 会计算 y 以及 z 吗？",
    "若 x 为真值，x or y 是否对 y 求值并返回一个字符串？",
    "buf 为假值时，buf and buf[2] 是否会访问下标 3？",
    "buf 为假值时，buf and buf[1] 是否会执行索引操作？",
])
def test_different_or_compound_targets_fail_closed(q):
    with pytest.raises(Unresolved):
        project(q, [], [RULE])


def test_ambiguous_prerequisites_are_rejected():
    other = Proposal("x or y evaluates y only if x is truthy.", "other")
    with pytest.raises(Unresolved):
        project("若 x 为真值，x or y 会计算 y 吗？", [], [RULE, other])


def test_layer_is_explicit_and_bound_to_receiver():
    assert project("files 的 files.clone() 复制了哪一层？", [], [NOTE]).value == "outer dictionary"
    with pytest.raises(Unresolved):
        project("items.clone() 复制了哪一层？", [], [NOTE])


def test_read_unit_and_result_from_same_call():
    q = "调用 push(obj) 每次插入多少个元素？"
    assert project(q, [], [OP]).value == "添加一项。"
    assert project("该方法的返回值是什么？", [], [OP], OP, q).value == "True"


@pytest.mark.parametrize("q", [
    "调用 push(obj) 两次会增加多少个元素？",
    "调用 push(obj) 会增加多少个字节？",
    "调用 push(obj) 会添加几项以及返回什么？",
    "调用 push(other) 会添加几项？",
])
def test_no_inference_beyond_single_explicit_call(q):
    with pytest.raises(Unresolved):
        project(q, [], [OP])


def test_cannot_borrow_result_from_neighbor():
    changed = Proposal(OP.answer.replace("True", "False"), "other")
    with pytest.raises(Unresolved):
        project("这个方法返回什么？", [], [changed], OP, "调用 push(obj) 每次插入几项？")


@pytest.mark.parametrize("replies", [["0"], ["1", "0"]])
def test_evidence_veto_still_applies_to_each_part(monkeypatch, replies):
    c = Chunk("tutorial.md", "Example", 1, 1, OP.answer)
    seq = iter(replies)
    def model(port, path, data, timeout):
        return {"model":"demo","choices":[{"message":{"content":next(seq)},"finish_reason":"stop"}]}
    monkeypatch.setattr(local_reader,"request",model)
    result = answer_for_demo("调用 push(obj) 一次插入几项？这个方法返回什么？",
                             {c.chunk_id:c}, (9999, "demo"))
    assert result.refused and not result.claims and not result.citations and next(seq, None) is None
