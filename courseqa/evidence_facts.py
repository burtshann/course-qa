"""Read small explicit examples. No execution, imports, expression evaluation or corpus IDs."""
import ast
import re
from dataclasses import dataclass

from courseqa.evidence_bindings import exception_request, exceptions, operation_request, operations
from courseqa.evidence_relations import POLAR_MODAL, logic_expression, required_truth
from courseqa.grounding import Proposal


@dataclass(frozen=True)
class Fact:
    source: Proposal
    value: str
    assertion: str | None = None
    premise: str | None = None

    def verification_text(self):
        """State the referent of a short answer for the same independent support check."""
        return self.assertion or self.value


class Unresolved(ValueError):
    """A structural question has no unambiguous permitted projection."""


def parse(text, mode="exec"):
    if len(text.encode()) > 480:
        return None
    try:
        return ast.parse(text, mode=mode)
    except (ValueError, SyntaxError, RecursionError):
        return None


def normalized(text):
    return re.sub(r"[\s\u0060]", "", text).replace("'", '"')


def one(values):
    found = set(values)
    if len(found) != 1:
        raise Unresolved
    return found.pop()


def ordinal(text):
    # Only a single explicit position, never implicit arithmetic.
    last = r"(?:最末一?|最后一)(?:个|位|项|名|条)"
    if text.count("第") + len(re.findall(last, text)) != 1:
        raise Unresolved
    indices = re.findall(r"第[^\S\r\n]*([一二三四五六七八九1-9])[^\S\r\n]*(?:个|位|项|名|条)", text)
    if len(indices) == 1:
        n, = indices
        return int(n)-1 if n.isdigit() else "一二三四五六七八九".index(n)
    if not indices and re.search(last, text):
        return -1
    raise Unresolved


def simple_value(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant) and type(node.value) in (int, str, bool, type(None), float):
        return repr(node.value)
    raise Unresolved


def named(q, name):
    return bool(re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", q, re.ASCII))


_CONDITION = re.compile(
    r"(?P<name>[a-zA-Z_]\w*|它|该参数|这个参数)\s*(?:是|为|等于|\bis\b)\s*(?P<value>None|True|False)(?!\w)",
    re.ASCII)
_ASSIGNMENT = re.compile(r"赋(?:了|给|成|值|予|什么|哪)|初始(?:化|值)|设为|设置为|改为|变成")


def branch_assignment(q, code, context, previous):
    """Read exactly one direct assignment guarded by the stated identity test.

    A default in the signature, the test itself and the final return are not
    evidence for the RHS. Deliberately avoid evaluating expressions or paths.
    """
    text = q.replace(chr(96), "")
    found = list(_CONDITION.finditer(text))
    if len(found) != 1 or re.search(r"否则|不是|不为|返回|之后又|以及|(?:^|[，, ])为什么|如何|还是|是否|吗|[&|]", text):
        raise Unresolved
    guard, = found
    values = []
    for src in code:
        if context is not None and context != src:
            continue
        tree = parse(src.answer)
        if tree is None:
            continue
        functions = [f for f in tree.body if isinstance(f, ast.FunctionDef)]
        if len(functions) != 1:
            continue
        fn, = functions
        if not context and not named(text, fn.name):
            continue
        args = fn.args
        params = {p.arg for p in args.posonlyargs + args.args + args.kwonlyargs}
        name = guard["name"]
        if not name.isascii():
            name = one(p for p in params if named(previous, p))
        if name not in params:
            continue
        tokens = set(re.findall(r"\b[a-zA-Z_]\w*\b", text, re.ASCII))
        if tokens - {fn.name, name, guard["value"], "is", "if", "def"}:
            continue
        for stmt in fn.body:
            if not isinstance(stmt, ast.If) or len(stmt.body) != 1:
                continue
            test = stmt.test
            if not (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name)
                    and test.left.id == name and len(test.ops) == 1 and isinstance(test.ops[0], ast.Is)
                    and isinstance(test.comparators[0], ast.Constant)
                    and repr(test.comparators[0].value) == guard["value"]):
                continue
            assign, = stmt.body
            if not (isinstance(assign, ast.Assign) and len(assign.targets) == 1
                    and isinstance(assign.targets[0], ast.Name) and assign.targets[0].id == name):
                continue
            rhs = assign.value
            if not (isinstance(rhs, ast.Constant)
                    or isinstance(rhs, (ast.List, ast.Tuple)) and not rhs.elts
                    or isinstance(rhs, ast.Dict) and not rhs.keys):
                continue
            statement = ast.get_source_segment(src.answer, assign)
            if statement and "\n" not in statement:
                values.append(Fact(src, statement))
    if len(values) != 1:
        raise Unresolved
    return values[0]


def function_fact(q, code, context, intent):
    choices = []
    identifiers = set(re.findall(r"[a-zA-Z_]\w*", q, re.ASCII))
    for src in code:
        if context is not None and src != context:
            continue
        tree = parse(src.answer)
        if tree is None:
            continue
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        for fn in functions:
            args = fn.args
            params = args.posonlyargs + args.args
            if context and intent == "default":
                # An implicit function must be unique in the cited block. Only
                # an actual parameter can name the requested default.
                names = identifiers - {"def", fn.name}
                if (len(functions) != 1 or len(names) != 1 or
                        not names <= {p.arg for p in params + args.kwonlyargs}):
                    continue
            elif not named(q, fn.name):
                if not context or len(functions) != 1 or identifiers - {"return", "def"}:
                    continue
            if intent == "return":
                # A single, explicit terminal return. No path or call inference.
                returns = [v for v in ast.walk(fn) if isinstance(v, ast.Return)]
                if len(returns) == 1 and returns[0] is fn.body[-1] and isinstance(returns[0].value, ast.Name):
                    choices.append(Fact(src, returns[0].value.id))
            elif intent == "default":
                defaults = list(zip(params[::-1], args.defaults[::-1]))
                defaults.extend(zip(args.kwonlyargs, args.kw_defaults))
                for param, value in defaults:
                    if value is not None and named(q, param.arg) and isinstance(value, ast.Constant):
                        literal = simple_value(value)
                        choices.append(Fact(src, literal, f"函数 {fn.name} 的参数 {param.arg} 的默认值是 {literal}。"))
            elif not (args.vararg or args.kwarg or args.kwonlyargs):
                choices.append(Fact(src, str(len(params))))
    return one(choices)


def nested_count(q, code, context=None):
    pos = ordinal(q)
    if not re.search(r"列表|整数", q) or re.search(r"字符串|小数|布尔|不同|唯一|重复|之后|之前|最初|原先", q):
        raise Unresolved
    choices = []
    for src in code:
        if context and src != context:
            continue
        tree = parse(src.answer)
        for stmt in tree.body if tree else ():
            if not isinstance(stmt, ast.Assert) or not isinstance(stmt.test, ast.Compare):
                continue
            t = stmt.test
            if not (len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)
                    and isinstance(t.left, ast.Name) and named(q, t.left.id)):
                continue
            if set(re.findall(_NAME, q)) - {"assert", t.left.id}:
                raise Unresolved
            outer = t.comparators[0]
            if (not isinstance(outer, ast.List) or not outer.elts or pos >= len(outer.elts)
                    or any(not isinstance(v, ast.List) for v in outer.elts)):
                raise Unresolved
            inner = outer.elts[pos]
            if not all(isinstance(v, ast.Constant) and type(v.value) is int for v in inner.elts):
                raise Unresolved
            # Only a standalone assertion can supply an independent, locatable line.
            statement = ast.get_source_segment(src.answer, stmt)
            if (not statement or stmt.lineno != stmt.end_lineno or stmt.msg is not None
                    or statement != src.answer.splitlines()[stmt.lineno-1]):
                raise Unresolved
            n = str(len(inner.elts))
            index = pos + 1 if pos >= 0 else len(outer.elts)
            detail = f"{n} 个。{t.left.id} 的第{index}个内层列表为 {ast.unparse(inner)}。"
            choices.append(Fact(context or Proposal(statement, src.chunk_id), n, detail))
    if len(choices) != 1:
        raise Unresolved
    return choices[0]


def inline_facts(q, lines, intent):
    """Only inspect explicit examples with a matching expression and its stated result."""
    for src in lines:
        text = src.answer
        spans = list(re.finditer(r"\x60([^\x60\n]{1,300})\x60", text))
        if intent == "methods":
            if not re.search(r"\bmethods\b.*\breturn strings?\b", text, re.I):
                continue
            names = [m[1][:-2] for m in spans if re.fullmatch(r"[A-Za-z_]\w*\(\)", m[1])]
            if names and len(names) == len(set(names)) == len(spans):
                yield Fact(src, str(len(names)))
            continue
        for m in spans:
            token = m[1]
            if intent == "precision":
                # Distinguish the precision marker from unrelated digits in the expression.
                if re.match(r"""[fF]["']""", token):
                    match = re.findall(r":\.(\d)[a-zA-Z]\}", token)
                    if len(match) == 1:
                        yield Fact(src, match[0])
                continue
            expr = parse(token, "eval")
            if expr is None:
                continue
            node = expr.body
            if intent in ("slots", "argument"):
                if not isinstance(node, ast.Call) or node.keywords or not node.args:
                    continue
                callee = ast.get_source_segment(token, node.func)
                if not callee or not named(q, callee) or any(isinstance(a, ast.Starred) for a in node.args):
                    continue
                if intent == "slots" and all(isinstance(a, ast.Name) for a in node.args):
                    yield Fact(src, str(len(node.args)))
                if intent == "argument":
                    pos = ordinal(q)
                    if pos < len(node.args) and isinstance(node.args[pos], ast.Constant):
                        yield Fact(src, simple_value(node.args[pos]))
                continue
            anchors = [token]
            if isinstance(node, ast.Call) and len(node.args) == 1 and isinstance(node.args[0], ast.Call):
                anchors.append(ast.get_source_segment(token, node.args[0]))
            if not any(a and re.search(r"(?<![a-zA-Z0-9_])" + re.escape(normalized(a)), normalized(q))
                       for a in anchors):
                continue
            tail = text[m.end():].split(". ", 1)[0]
            if intent == "chars" and isinstance(node, ast.Subscript):
                match = re.search(r'\b(?:producing|gives|yields)\s+\x60([^\x60]+)\x60', tail)
                val = parse(match[1], "eval") if match else None
                if val and isinstance(val.body, ast.Constant) and isinstance(val.body.value, str):
                    yield Fact(src, str(len(val.body.value)))
            if intent in ("items", "position"):
                match = re.match(r"\s+(?:is|gives|yields)\s+\x60([^\x60]+)\x60", tail)
                val = parse(match[1], "eval") if match else None
                if val is None or not isinstance(val.body, (ast.List, ast.Tuple)):
                    continue
                elements = val.body.elts
                if not all(isinstance(e, ast.Constant) for e in elements):
                    continue
                if intent == "items":
                    yield Fact(src, str(len(elements)))
                elif elements and (pos := ordinal(q)) < len(elements):
                    yield Fact(src, simple_value(elements[pos]))


def asks_about_rhs(suffix, right):
    """Accept one evaluation action, never e.g. '计算 b 的返回值' or '跳过计算'."""
    target = rf"(?:{re.escape(right)}|右(?:边|侧|操作数|项)|第[二2]个操作数)"
    action = rf"(?:(?:计算|求值|检查|访问){target}|对{target}求值|求{target}的值)"
    if index := re.search(r"\[(\d+)\]", right):
        action = rf"(?:{action}|(?:执行|进行|计算)?(?:索引|下标)(?:操作|访问)?|访问(?:索引|下标){index[1]})"
    return re.fullmatch(rf"(?:还|再|需要|继续|去)?{action}[吗呢]?[?？。]?", re.sub(r"\s+", "", suffix))


def excluded_evaluation(q, expr, lines, *, followup=False):
    """If evaluation requires P, an explicit not-P rules it out.

    Do not infer evaluation just because P holds. Only project a single,
    affirmative yes/no question about the right operand.
    """
    left, _, right = expr.groups()
    text = q.replace(chr(96), "")
    rest = text[:expr.start()] + " " + text[expr.end():]
    modal = POLAR_MODAL.search(rest)
    if not (modal or re.search(r"会|是否|还要|需要", rest)):
        return None
    if not re.search(r"计算|求值|检查|索引|下标|访问|求.+的值", rest):
        return None
    predicate = (rf"(?<!\w)(?:{re.escape(left)}|左(?:侧|边|操作数))\s*"
                 r"(?:已经)?(?:为|是)\s*([真假])值")
    premise = re.search(predicate, rest, re.ASCII)
    if not premise:
        return None
    second = re.search(r"第\s*[二2]\s*个操作数", rest)
    target = second or named(rest, right) or re.search(r"右(?:边|侧|操作数|项)", rest)
    indexed = "[" in right and re.search(r"索引|下标", rest)
    if not (target or indexed):
        return None
    # The negative syllable belongs to the question only inside one A-not-A
    # modal. Keep offsets and the original question for the independent check.
    if modal:
        if modal.start() < premise.end() or not asks_about_rhs(rest[modal.end():], right):
            raise Unresolved
        rest = rest[:modal.start()] + " " * len(modal[0]) + rest[modal.end():]
    if (re.search(r"不|无须|无需|没|跳过|省略|避免|除了|还是|或是|同时|以及|为何|为什么|返回|结果|身份|类型|必要|充分"
                  r"|几个|多少|几次|报错|异常|安全|成功|副作用|顺序|地址|对象|得到", rest)
            or left == right
            or len(re.findall(r"[真假]值", rest)) != 1):
        raise Unresolved
    rest = rest[:premise.start()] + " " + rest[premise.end():]
    if second:
        rest = rest.replace(second[0], "", 1)
        if re.search(r"第|左(?:边|侧|操作数)", rest):
            raise Unresolved
    names = set(re.findall(r"\b[a-zA-Z_]\w*(?:\[\d+\])?", rest, re.ASCII))
    index = re.search(r"\[(\d+)\]", right)
    numbers = set(re.findall(r"\d+", rest.replace(right, "")))
    if names - {right} or numbers - ({index[1]} if index else set()):
        raise Unresolved
    proofs = [(src, truth) for src in lines if (truth := required_truth(expr, src.answer))]
    src, truth = one(proofs)
    if premise[1] != truth:
        answer = f"不会。只有 {left} 为{truth}值时才会对 {right} 求值。"
        # Carry the user's stated premise, never the source's required truth.
        stated = f"{left} 为{premise[1]}值"
        detail = None
        if second:
            detail = (f"不会。第一个操作数 {left} 为{premise[1]}值，"
                      f"不满足计算第二个操作数 {right} 所需的{truth}值条件。")
        elif followup and not named(rest, right) and (rhs := re.search(r"右(?:侧|边|项|操作数)", rest)):
            detail = f"不会。左操作数 {stated}，不满足计算{rhs[0]} {right} 所需的{truth}值条件。"
        elif not named(premise[0], left):
            detail = f"{answer}题设左操作数 {stated}，因此不会对右侧的 {right} 求值。"
        return Fact(src, answer, detail, premise=stated)
    return None


def condition_fact(q, lines, *, followup=False):
    """Extract the direction explicitly stated by 'only if', never its converse."""
    expr = logic_expression(q)
    if not expr:
        return None
    if re.search(r"充分|充要|只要|足以|sufficient|if and only if", q, re.I):
        raise Unresolved
    if not re.search(r"必要(?:条件|前提)|necessary (?:condition|requirement)|"
                     r"(?:什么时候|何时|什么条件下|哪种情况下)才|需要什么条件|真值必须怎样", q, re.I):
        return excluded_evaluation(q, expr, lines, followup=followup)
    if (not re.search(r"求值|计算|检查|索引|下标|求右|evaluat|indexing", q, re.I)
            or re.search(r"左(?:边|侧|操作数)|返回|结果|类型|身份|为什么|是否|同时|以及|吗|否定|不(?:去)?(?:计算|求值|访问)|跳过"
                         r"|报错|异常|安全|成功|副作用|顺序|地址|对象|得到|\b(?:left|return|result|not)\b", q, re.I | re.ASCII)):
        raise Unresolved
    left, _, right = expr.groups()
    # Remove the exact expression first. The requested target must be the RHS.
    text = q.replace(chr(96), "")
    remaining = text[:expr.start()] + " " + text[expr.end():]
    if (re.search(r"\b(?:and|or)\b", remaining, re.ASCII)
            or not (named(remaining, right) or re.search(r"右(?:边|侧|操作数|项)|\bright\b", remaining, re.ASCII)
                    or "[" in right and re.search(r"索引|下标|indexing", remaining))):
        raise Unresolved
    if re.search(r"[\u3400-\u9fff]", q):
        ids = re.findall(r"\b[a-zA-Z_]\w*(?:\[\d+\])?", remaining, re.ASCII)
        allowed = {right}
        if re.search(rf"(?<!\w){re.escape(left)}\s*的真值必须怎样", remaining, re.ASCII):
            allowed.add(left)
        if set(ids) - allowed or re.search(r"如果|若|假如|为[真假]值|是[真假]值|一定|就会|能否", remaining):
            raise Unresolved
    matches = []
    for src in lines:
        truth = required_truth(expr, src.answer)
        if truth:
            matches.append(Fact(src, f"对 {right} 求值的必要条件是 {left} 为{truth}值。"))
    return one(matches)


_CALL = re.compile(r"\b(?:[A-Za-z_]\w*\.)?[A-Za-z_]\w*\((?:[A-Za-z_]\w*)?\)", re.ASCII)


def method_fact(q, lines, context, previous):
    """Read an explicit target, item count or return from one named method sentence."""
    layer = re.search(r"哪(?:一)?层", q)
    added = re.search(r"(?:追加|添加|增加|插入).{0,5}(?:几|多少)(?:个|项|条)", q)
    follow = context and re.search(r"(?:这个|该|上述)方法", q) and "返回" in q
    if not (layer or added or follow):
        return None
    calls = _CALL.findall(previous if follow else q)
    if not calls and not follow:
        return None
    if (len(calls) != 1 or re.search(r"为什么|如何|同时|以及|还是|是否|不|如果|假设|版本|地址|类型|身份|改成|多次", q)
            or bool(layer) + bool(added) + bool("返回" in q) != 1):
        raise Unresolved
    call, = calls
    receiver = {call.split(".", 1)[0]} if "." in call and not follow else set()
    extra = set(re.findall(r"[A-Za-z_]\w*", q if follow else q.replace(call, ""), re.ASCII))
    if extra - receiver:
        raise Unresolved
    if added and re.search(r"[二两三四五六七八九十\d]\s*次|字节|引用|副本|可变对象", q):
        raise Unresolved
    label = r"\x60" + re.escape(call) + r"\x60"
    facts = []
    for src in lines:
        if context and src != context:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", src.answer):
            if layer:
                rule = rf"[Uu]se {label} to copy the (outer|inner) (list|dictionary|set|tuple)\."
                if m := re.fullmatch(rule, sentence):
                    facts.append(Fact(src, m[1] + " " + m[2]))
            else:
                rule = (rf"{label} (?:adds|inserts|appends) (?:a single|one) (?:item|element)"
                        r"(?: and returns \x60(None|True|False)\x60)?\.")
                if m := re.fullmatch(rule, sentence):
                    if added:
                        facts.append(Fact(src, "添加一项。"))
                    elif m[1]:
                        facts.append(Fact(src, m[1]))
    return one(facts)


_INTEGER = r"-?(?:0|[1-9][0-9]*)"
_DIVISION = rf"{_INTEGER}\s*//\s*{_INTEGER}"
_CONVERSION = r"""int\((?:"[0-9.+-]+"|'[0-9.+-]+')\)"""
_NAME = r"[A-Za-z_][a-zA-Z_0-9]*"


def member_count(q, lines):
    """Count an explicit, exhaustive enumeration for one literal set example."""
    call = rf"set\(\[{_INTEGER}(?:,{_INTEGER})*\]\)"
    text = normalized(q)
    matches = list(re.finditer(call, text))
    if len(matches) != 1 or re.search(r"\d\s+\d", q):
        raise Unresolved
    m, = matches
    example = m[0]
    # Allow a framing clause, but never discard a filter or a second request.
    if not re.fullmatch(r"(?:请)?(?:看|对于|在|把|将)?(?:(?:示例|讲义|例子|笔记)(?:中|里)?的?)?(?:集合)?",
                        text[:m.start()]):
        raise Unresolved
    if not re.fullmatch(
            r"(?:在?(?:示例|讲义|例子))?(?:(?:当作|当成|看作|作为)集合看?)?[，,]?"
            r"(?:这个集合|该集合|集合)?(?:中|里面?|内|的)?(?:去重后)?(?:一共|总共|共)?"
            r"(?:包含|有|含有)?(?:几[个项]|多少个?)(?:不同的?|不重复的?)?(?:成员|元素)[？?]?",
            text[m.end():]):
        raise Unresolved
    literals = set(re.findall(_INTEGER, example))
    choices = []
    item = rf"\x60({_INTEGER})\x60"
    for src in lines:
        for sentence in re.split(r"(?<=[.!?])\s+", src.answer):
            m = re.fullmatch(r"\x60([^\x60]+)\x60 contains (.+)\.", sentence)
            if not m or normalized(m[1]) != example:
                continue
            if not re.fullmatch(item + rf"(?:(?:, {item})*,? and {item})?", m[2]):
                raise Unresolved
            values = re.findall(item, m[2])
            if (len(values) != len(set(values)) or "-0" in values
                    or set(values) != literals or re.search(r"\d\s+\d", m[1])):
                raise Unresolved
            n = str(len(values))
            choices.append(Fact(src, n, f"{m[1]} 的元素是 {'、'.join(values)}，共有 {n} 个元素。"))
    return one(choices)


def stated_example(q, lines):
    """Read adjacent, explicit predicates only. Never compute a result from a call."""
    text = q.replace(chr(96), "").strip()
    division = re.fullmatch(
        rf"(?:(?:讲义|笔记|例子|示例)(?:中|里)?)?(分子为负的)?(?:整除)?(?:算例|示例)?[，, ]*\s*({_DIVISION})\s*(?:算出来|的结果|的值)?"
        r"(?:等于|是|为)(?:多少|几)[？?]?", text)
    if division:
        label, expr = division.groups()
        if label and not expr.startswith("-"):
            raise Unresolved
        examples = rf"(?:^|\. |, (?:and )?)\x60({_DIVISION})\x60 (?:gives|yields) \x60({_INTEGER})\x60(?=[,.]|$)"
        return one(Fact(src, result, f"{example} 等于 {result}。") for src in lines
                   for example, result in re.findall(examples, src.answer)
                   if normalized(expr) == normalized(example))

    choice = re.fullmatch(
        rf"(?:(?:笔记|讲义)(?:提到的|中的)?)?(?:两种写法)?\s*({_CONVERSION})\s*(?:和|与|、)\s*({_CONVERSION})"
        r"\s*[，,中 ]*(?:哪一?[个种项])(?:不能|无法)解析为整数[？?]?", text)
    if choice:
        calls = {normalized(c) for c in choice.groups()}
        if len(calls) != 2:
            raise Unresolved
        facts = []
        for src in lines:
            sentences = re.split(r"(?<=[.!?])\s+", src.answer)
            successes, failures = [], []
            for sentence in sentences:
                match = re.fullmatch(rf"\x60({_CONVERSION})\x60 (.+)\.", sentence)
                if match and normalized(match[1]) in calls:
                    if match[2] == "converts a numeric string to an integer":
                        successes.append(match[1])
                    elif re.fullmatch(r"raises \x60ValueError\x60(?: because [a-zA-Z ]+)?", match[2]):
                        failures.append(match[1])
            if successes or failures:
                ok, bad = one(successes), one(failures)
                if normalized(ok) == normalized(bad):
                    raise Unresolved
                facts.append(Fact(src, f"{bad} 不能解析为整数，会引发 ValueError。"))
        return one(facts)

    arg = re.fullmatch(
        rf"(?:在)?异常处理(?:段|示例|例子|代码)?(?:中|里)?(?:把|将)哪(?:个|一个)变量"
        rf"(?:传给|传入)了?\s*({_NAME})[？?]?", text)
    if arg:
        # Keep a single bare name in the call wrapped by the exception handler.
        rule = (rf"(?:For example, )?[Ww]rap \x60{re.escape(arg[1])}\(({_NAME})\)\x60"
                rf" in \x60try\x60 and catch \x60{_NAME}\x60(?: when [a-zA-Z ]+)?\.")
        return one(Fact(src, m[1], f"传给 {arg[1]} 的变量是 {m[1]}。") for src in lines
                   for s in re.split(r"(?<=[.!?])\s+", src.answer) if (m := re.fullmatch(rule, s)))

    block = re.fullmatch(
        rf"(?:讲义|示例|笔记)?(?:中|里)?(?:把|将)\s*({_NAME}\({_NAME}\))\s*"
        r"(?:放在|包在)哪(?:个|一个)(?:语句|代码)?块(?:中|里)?(?:尝试解析)?[？?]?", text)
    if block:
        rule = (rf"(?:For example, )?[Ww]rap \x60{re.escape(block[1])}\x60 in \x60(try)\x60"
                rf" and catch \x60{_NAME}\x60(?: when [a-zA-Z ]+)?\.")
        return one(Fact(src, m[1], f"{block[1]} 放在 {m[1]} 块中。") for src in lines
                   for s in re.split(r"(?<=[.!?])\s+", src.answer) if (m := re.fullmatch(rule, s)))

    if operands := operation_request(text):
        expr = " ".join(operands)
        return one(Fact(src, f"{expr} 计算的是{result}。") for src in lines
                   for result in operations(src.answer, operands))
    if call := exception_request(text):
        return one(Fact(src, name) for src in lines for name in exceptions(src.answer, call))
    return None


def project(q, code, lines, context=None, previous=""):
    """None leaves the regular reader in control. Ambiguity on a recognized intent fails closed."""
    condition = condition_fact(q, lines, followup=context is not None)
    if condition is not None:
        return condition
    method = method_fact(q, lines, context, previous)
    if method is not None:
        return method
    if context is None:
        example = stated_example(q, lines)
        if example is not None:
            return example
    if (_ASSIGNMENT.search(q) and (context or re.search(r"函数|代码|示例", q))
            and re.search(r"\b(?:None|True|False)\b|否则|若|如果|当.+时", q, re.ASCII)
            and not re.search(r"哪(?:一)?条条件|什么条件|用什么判断", q)):
        return branch_assignment(q, code, context, previous)
    count = bool(re.search(r"几[个项位]|多少(?:[个项位]|[^？?]{0,8}(?:元素|成员))|数一数|数量", q))
    intent = None
    if re.search(r"(?:return|返回).{0,12}(?:变量|标识符|名字)", q, re.I) and (
            re.search(r"return|函数体|示例代码", q, re.I) or context):
        intent = "return"
    elif re.search(r"(?:默认|缺省)(?:值|写成|是)", q) and (
            context or re.search(r"代码|函数|形参|\bdef\b", q, re.ASCII)):
        if re.search(r"版本|属性|存放|内存|地址|类型|创建|来源|何时|什么时候|求值|执行", q):
            raise Unresolved
        intent = "default"
    elif count and not re.search(r"第几", q):
        if "形参" in q or "def " in q:
            intent = "parameters"
        elif "断言" in q or "assert" in q:
            intent = "nested"
        elif "字符" in q and "切片" in q:
            intent = "chars"
        elif "方法" in q and "字符串" in q:
            intent = "methods"
        elif re.search("成员|元素", q) and "set(" in normalized(q):
            intent = "members"
        elif "位置" in q or "参数" in q:
            intent = "slots"
        elif "展开" in q or "列表" in q:
            intent = "items"
    elif re.search(r"点号|小数点", q) and re.search("格式|f-string", q, re.I):
        intent = "precision"
    elif re.search(r"第\s*\S\s*个实参", q):
        intent = "argument"
    elif re.search(r"(?:最末一?|最后一|第\s*\S\s*)项", q) and "列表" in q:
        intent = "position"
    if not intent:
        return None
    # Do not answer only the extractable fragment of a more complex request.
    if re.search(r"为什么|如何|复杂度|优先级|异常|能否|会不会|是否|还是|并且|以及|同时|分别|顺便|吗|若|假如|如果"
                 r"|除了|不含|不算|不包括|排除|其中|大于|小于|满足|奇数|偶数|非零|正数|负数|改为|改成|换成"
                 r"|(?:和|与|及|并|再).{0,8}(?:多少|什么|哪|给出|解释|说明)|[？?](?!只数).+", q):
        raise Unresolved
    if intent in ("methods", "precision"):
        # Example-specific names and numeric literals must be in the source.
        anchors = re.findall(r"[A-Za-z_]\w*|\d+", q, re.ASCII)
        lines = [p for p in lines if all(named(p.answer, name) for name in anchors)]
    if intent in ("return", "default", "parameters"):
        return function_fact(q, code, context, intent)
    if intent == "nested":
        return nested_count(q, code, context)
    if intent == "members":
        return member_count(q, lines)
    return one(inline_facts(q, lines, intent))
