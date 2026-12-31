"""Contract tests on unfamiliar identifiers, literal values and contradictory nearby prose."""
import pytest
from courseqa import local_reader
from courseqa.corpus import Chunk
from courseqa.evidence_checks import check_claim
from courseqa.evidence_facts import project, Unresolved
from courseqa.evidence_reader import answer_checked
from courseqa.grounding import Proposal
from courseqa.evidence_scope import apply_scope


def ask(monkeypatch, q, code, replies):
    text = "The default is None. This is not the branch assignment.\n~~~python\n" + code + "\n~~~"
    c = Chunk("manual.md", "Examples", 1, len(text.splitlines()), text)
    sent = []
    seq = iter(replies)
    def fake(port,path,data,timeout):
        sent.append(data["messages"][-1]["content"])
        return {"model":"test","choices":[{"message":{"content":next(seq)},"finish_reason":"stop"}]}
    monkeypatch.setattr(local_reader,"request",fake)
    part = apply_scope(answer_checked(q,{c.chunk_id:c},(12500,"test")))
    return part,sent


EXAMPLE = "def collect(key, cache=None):\n    if cache is None:\n        cache = {}\n    return cache"
SOURCE = Proposal(EXAMPLE, "source")
FIRST = "collect 函数的 cache 默认值是什么？"


@pytest.mark.parametrize("literal", ["None", "False", "3", "'None'"])
def test_verifier_checks_the_actual_binding_and_keeps_the_value(monkeypatch, literal):
    code = f"def build(x, *, flag={literal}):\n    return x"
    q = "build 函数中 flag 的默认值是什么？"
    part, sent = ask(monkeypatch, q, code, ["1"])
    assert len(sent) == 1 and q in sent[0] and code in sent[0]
    assert sent[0].endswith(f"答案：函数 build 的参数 flag 的默认值是 {literal}。")
    assert part.explanation == literal and part.evidence.quote == code


def test_verifier_can_still_reject_a_default(monkeypatch):
    part, sent = ask(monkeypatch, FIRST, EXAMPLE, ["0"])
    assert len(sent) == 1
    assert part.refused and not part.claims and not part.explanation


def test_two_parameters_with_equal_defaults_are_distinct():
    code = Proposal("def load(port=None, address=None):\n    return port", "src")
    with pytest.raises(Unresolved):
        project("load 函数中 port 和 address 默认值是什么？", [code], [])


def test_verifier_keeps_default_and_return_separate(monkeypatch):
    part, sent = ask(monkeypatch, FIRST+"该函数的 return 后是哪个变量？", EXAMPLE, ["1", "1"])
    assert "答案：函数 collect 的参数 cache 的默认值是 None。" in sent[0]
    assert sent[1].endswith("答案：cache") and part.explanation == "None\ncache"


@pytest.mark.parametrize("follow",[
    "该示例里当 cache 是 None 时给它赋了什么初始值？",
    "这个函数中它为 None 时被初始化成什么？",
    "同一段代码里 cache is None 时 cache 被设为什么？",
    "当 cache 是 None 时给它赋了什么值？",
])
def test_followup_binds_exact_rhs(monkeypatch, follow):
    p,events=ask(monkeypatch,FIRST+follow,EXAMPLE,["1","1"])
    assert not p.refused and p.explanation=="None\ncache = {}"
    assert p.evidence.quote==EXAMPLE and len(p.citations)==1 and len(p.claims)==2
    assert len(events)==2 and "cache = {}" in events[1] and "This is not" not in events[1]


def test_three_semantic_positions(monkeypatch):
    p,_=ask(monkeypatch,FIRST+"这个例子里 cache 为 None 时赋了什么初始值？该函数的 return 后是哪个变量？",
            EXAMPLE,["1","1","1"])
    assert not p.refused and [c.explanation for c in p.claims]==["None","cache = {}","cache"]


@pytest.mark.parametrize("q", [
    "该示例里 cache 不是 None 时赋什么值？",
    "当 cache 是 False 时赋了什么值？",
    "在同一个例子中当 missing 是 None 时给它赋什么初始值？",
    "该例子里当 cache 是 None 时给 key 赋了什么值？",
    "该例子里当 cache 是 None 时给它赋值以及返回什么？",
])
def test_ambiguous_followups_do_not_leak_first_answer(monkeypatch,q):
    part,_=ask(monkeypatch,FIRST+q,EXAMPLE,["1","1"])
    assert part.refused and not part.answer and not part.citations and not part.claims


@pytest.mark.parametrize("replacement", [
    "cache = make_cache()",
    "key = {}",
    "cache = [key]",
    "cache = {}\n        cache = []",
    "return None",
])
def test_never_evaluate_or_take_wrong_assignment(replacement):
    block=Proposal(EXAMPLE.replace("cache = {}",replacement),"t")
    with pytest.raises(Unresolved):
        project("当 cache 是 None 时赋什么值？", [block], [], block, FIRST)


def test_unsupported_verifier_response_fails_closed(monkeypatch):
    p,_=ask(monkeypatch,FIRST+"该函数里当 cache 是 None 时赋什么初始值？",EXAMPLE,["1","0"])
    assert p.refused and not p.citations and not p.claims


def test_followup_must_not_read_second_block(monkeypatch):
    first=EXAMPLE.replace("cache = {}", "cache = make_cache()")
    text=first+"\n~~~\n~~~python\n"+EXAMPLE.replace("collect","unrelated")
    p,_=ask(monkeypatch,FIRST+"该示例里当 cache 是 None 时赋什么值？",text,["1","1"])
    assert p.refused and not p.explanation


@pytest.mark.parametrize("q,a,quote", [
    ("x or y 返回哪个值？","x","x or y evaluates y only if x is false."),
    ("x and y 返回什么？","y","x and y evaluates y only when x is true. foo returns y."),
    ("x or y 返回什么？","x","x or y evaluates y conditionally, while bar returns x."),
    ("逻辑或的返回值是哪个？","x","x or y evaluates y conditionally."),
    ("x or y 何时计算右侧？","x 为真时返回 x","x or y evaluates y only when x is false."),
    ("a & b 和 a 是同一对象吗？","是","Two names refer to the same list. a & b computes intersection."),
    ("a | b 会产生新对象吗？","会","a | b computes the union."),
    ("-9 % 2 的余数符号由什么决定？","除数","9 % 2 gives 1. -9 // 2 gives -5."),
    ("-9 % 2 的值？","1","The remainder in 9 % 2 is 1. Negative indices count from the end."),
])
def test_related_facts_are_not_proof(q,a,quote):
    assert check_claim(q,a,quote)=="missing_relation"


@pytest.mark.parametrize("q,a,quote", [
    ("x or y 什么时候计算 y？","x 为假时","x or y evaluates y when x is false."),
    ("x and y 返回什么？","x 为假就返回 x","x and y returns x if x is false."),
    ("obj 和 alias 是同一对象吗？","是","Both refer to the same object."),
    ("a & b 会产生新对象吗？","会","The intersection a & b creates a new set."),
    ("余数的符号取决于哪个数？","除数","The remainder has the sign of the divisor."),
    ("9 % 2 结果？","1","The remainder in 9 % 2 is 1."),
])
def test_explicit_evidence_still_accepted(q,a,quote):
    assert check_claim(q,a,quote) is None


def test_followup_cannot_change_evaluation_into_return(monkeypatch):
    q = "u or v 在什么条件下计算 v？那它返回什么值？"
    text = "The expression u or v evaluates v only if u is false."
    c = Chunk("logic.md", "Boolean", 1, 1, text)
    replies = iter(["A|u 为假时。","1","A|返回 u。","1"])
    def fake(port,path,data,timeout):
        return {"model":"test","choices":[{"message":{"content":next(replies)},"finish_reason":"stop"}]}
    monkeypatch.setattr(local_reader,"request",fake)
    part = answer_checked(q,{c.chunk_id:c},(12500,"test"))
    assert part.refused and not part.claims and next(replies) == "A|返回 u。"


@pytest.mark.parametrize("follow", [
    "这个函数里形参 cache 的默认值是什么？",
    "上述代码中 cache 默认写成什么？",
    "那这个函数的 cache 缺省值是什么？",
])
def test_return_then_default(monkeypatch, follow):
    q = "collect 函数的 return 后是哪个变量？" + follow
    part, calls = ask(monkeypatch, q, EXAMPLE, ["1", "1"])
    assert not part.refused and part.explanation == "cache\nNone"
    assert len(calls) == 2 and "函数 collect 的参数 cache 的默认值是 None" in calls[-1]
    assert part.evidence.quote == EXAMPLE


@pytest.mark.parametrize("question", [
    "这个函数里形参 key 默认值是什么？",
    "这个函数中 miss 默认值是什么？",
    "这个函数里 other 的 cache 默认值是什么？",
    "这个函数中 key 和 cache 默认值是什么？",
    "这个函数里 cache 默认值何时求值？",
    "这个函数里 cache 默认值存放在哪个属性？",
])
def test_no_default_guesses(monkeypatch, question):
    q = "collect 函数的 return 后是哪个变量？" + question
    part, calls = ask(monkeypatch, q, EXAMPLE, ["1"])
    assert part.refused and not part.claims and not part.citations and len(calls) == 1


def test_implicit_function_must_be_unique():
    block = Proposal(EXAMPLE + "\ndef other(flag):\n    return flag", "src")
    with pytest.raises(Unresolved):
        project("这个函数中 cache 默认值是什么？", [block], [], block)
    with pytest.raises(Unresolved):
        project("这个函数中 cache 默认值是什么？", [SOURCE], [])


LOGIC = Proposal("The expression u or v evaluates v only if u is falsey. "
                 "The expression z and z[1] evaluates the indexing operation only if z is truthy.", "logic")


@pytest.mark.parametrize("question,expected", [
    ("u or v 中对右操作数求值的必要条件是什么？", "对 v 求值的必要条件是 u 为假值。"),
    ("计算 u or v 时求值 v 的必要前提是什么？", "对 v 求值的必要条件是 u 为假值。"),
    ("具体说说 z and z[1] 执行索引的必要条件。", "对 z[1] 求值的必要条件是 z 为真值。"),
    ("What is a necessary condition for evaluating v in u or v?", "对 v 求值的必要条件是 u 为假值。"),
])
def test_project_only_if(question, expected):
    fact = project(question, [], [LOGIC])
    assert fact.source == LOGIC and fact.value == expected


@pytest.mark.parametrize("q", [
    "u or v 中计算 v 的充分条件是什么？",
    "u or v 中计算右边的充要条件是什么？",
    "u or v 对 u 求值的必要条件是什么？",
    "u or v 中求值 x 的必要条件是什么？",
    "u and v 中对右项求值的必要条件是什么？",
    "u or v 中不计算 v 的必要条件是什么？",
    "u or v 中计算 v 的必要条件以及结果类型是什么？",
    "u or v or z 中计算 v 的必要条件是什么？",
    "z and z[2] 的下标求值的必要前提是什么？",
])
def test_no_reversals_or_unrelated_predicates(q):
    with pytest.raises(Unresolved):
        project(q, [], [LOGIC])


@pytest.mark.parametrize("line", [
    "u or v evaluates v if u is falsey.",
    "u or v evaluates v only if v is falsey.",
    "u or v evaluates w only if u is falsey.",
    "u or v evaluates v. A different expression evaluates v only if u is falsey.",
    "u or v evaluates v only if u is falsey and w is truthy.",
    "u or v evaluates v only if u is falsey. u or v evaluates v only if u is truthy.",
])
def test_only_if_requires_exact_grammatical_subject(line):
    with pytest.raises(Unresolved):
        project("u or v 中对右项求值的必要条件？", [], [Proposal(line, "src")])


def test_prerequisite_can_still_be_vetoed(monkeypatch):
    q = "u or v 中对右项求值的必要条件是什么？"
    c = Chunk("logic.md", "Conditions", 1, 1, LOGIC.answer)
    def veto(port, path, data, timeout):
        assert "必要条件是 u 为假值" in data["messages"][-1]["content"]
        return {"model": "test", "choices": [{"message": {"content": "0"}, "finish_reason": "stop"}]}
    monkeypatch.setattr(local_reader, "request", veto)
    result = answer_checked(q, {c.chunk_id: c}, (12500, "test"))
    assert result.refused and not result.claims and not result.citations
