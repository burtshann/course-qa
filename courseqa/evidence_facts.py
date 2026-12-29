"""Read small explicit examples. No execution, imports, expression evaluation or corpus IDs."""
import ast
import re
from dataclasses import dataclass

from courseqa.evidence_relations import logic_expression, required_truth
from courseqa.grounding import Proposal


@dataclass(frozen=True)
class Fact:
    source: Proposal
    value: str
    default_binding: tuple[str, str] | None = None

    def verification_text(self):
        """Make a literal default an explicit assertion without changing its display."""
        if self.default_binding is None:
            return self.value
        function, parameter = self.default_binding
        return f"函数 {function} 的参数 {parameter} 的默认值是 {self.value}。"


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
    indices = re.findall(r"第([一二三四五六七八九1-9])(?:个|位|项|名|条)", text)
    if len(indices) == 1:
        n, = indices
        return int(n)-1 if n.isdigit() else "一二三四五六七八九".index(n)
    if not indices and re.search(r"(?:最末一?|最后一)(?:个|位|项|名|条)", text):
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
                        choices.append(Fact(src, simple_value(value), (fn.name, param.arg)))
            elif not (args.vararg or args.kwarg or args.kwonlyargs):
                choices.append(Fact(src, str(len(params))))
    return one(choices)


def nested_count(q, code):
    pos = ordinal(q)
    choices = []
    for src in code:
        tree = parse(src.answer)
        for stmt in tree.body if tree else ():
            if not isinstance(stmt, ast.Assert) or not isinstance(stmt.test, ast.Compare):
                continue
            t = stmt.test
            if not (len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)
                    and isinstance(t.left, ast.Name) and named(q, t.left.id)):
                continue
            outer = t.comparators[0]
            if not isinstance(outer, ast.List) or not outer.elts or pos >= len(outer.elts):
                continue
            inner = outer.elts[pos]
            if isinstance(inner, ast.List) and all(isinstance(v, ast.Constant) and type(v.value) is int
                                                  for v in inner.elts):
                choices.append(Fact(src, str(len(inner.elts))))
    return one(choices)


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
            if intent == "members":
                match = re.fullmatch(r"\s+contains\s+(.+?)[.]?", tail)
                if match and re.fullmatch(r"\x60-?\d+\x60(?:(?:, |,? and )\x60-?\d+\x60)*", match[1]):
                    values = re.findall(r"\x60(-?\d+)\x60", match[1])
                    yield Fact(src, str(len(set(values))))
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


def excluded_evaluation(q, expr, lines):
    """If evaluation requires P, an explicit not-P rules it out.

    Do not infer evaluation just because P holds. Only project a single,
    affirmative yes/no question about the right operand.
    """
    left, _, right = expr.groups()
    text = q.replace(chr(96), "")
    rest = (text[:expr.start()] + " " + text[expr.end():]).replace("会不会", "会")
    if not re.search(r"会|是否", rest) or not re.search(r"计算|求值|检查|索引|下标|访问", rest):
        return None
    predicate = (rf"(?<!\w)(?:{re.escape(left)}|左(?:侧|边|操作数))\s*"
                 r"(?:为|是)\s*([真假])值")
    premise = re.search(predicate, rest, re.ASCII)
    if not premise:
        return None
    target = named(rest, right) or re.search(r"右(?:边|侧|操作数|项)", rest)
    indexed = "[" in right and re.search(r"索引|下标", rest)
    if not (target or indexed):
        return None
    if (re.search(r"不|无须|跳过|省略|避免|除了|还是|或是|同时|以及|为何|为什么|返回|结果|身份|类型|必要|充分", rest)
            or left == right
            or len(re.findall(r"[真假]值", rest)) != 1):
        raise Unresolved
    rest = rest[:premise.start()] + " " + rest[premise.end():]
    names = set(re.findall(r"\b[a-zA-Z_]\w*(?:\[\d+\])?", rest, re.ASCII))
    index = re.search(r"\[(\d+)\]", right)
    numbers = set(re.findall(r"\d+", rest.replace(right, "")))
    if names - {right} or numbers - ({index[1]} if index else set()):
        raise Unresolved
    proofs = [(src, truth) for src in lines if (truth := required_truth(expr, src.answer))]
    src, truth = one(proofs)
    if premise[1] != truth:
        return Fact(src, f"不会。只有 {left} 为{truth}值时才会对 {right} 求值。")
    return None


def condition_fact(q, lines):
    """Extract the direction explicitly stated by 'only if', never its converse."""
    expr = logic_expression(q)
    if not expr:
        return None
    if re.search(r"充分|充要|只要|足以|sufficient|if and only if", q, re.I):
        raise Unresolved
    if not re.search(r"必要(?:条件|前提)|necessary (?:condition|requirement)", q, re.I):
        return excluded_evaluation(q, expr, lines)
    if (not re.search(r"求值|计算|检查|索引|下标|evaluat|indexing", q, re.I)
            or re.search(r"左(?:边|侧|操作数)|返回|结果|类型|身份|为什么|是否|同时|以及|吗|否定|不(?:去)?(?:计算|求值|访问)|跳过"
                         r"|\b(?:left|return|result|not)\b", q, re.I | re.ASCII)):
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
        if set(ids) - {right}:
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


def project(q, code, lines, context=None, previous=""):
    """None leaves the regular reader in control. Ambiguity on a recognized intent fails closed."""
    condition = condition_fact(q, lines)
    if condition is not None:
        return condition
    method = method_fact(q, lines, context, previous)
    if method is not None:
        return method
    if (_ASSIGNMENT.search(q) and (context or re.search(r"函数|代码|示例", q))
            and re.search(r"\b(?:None|True|False)\b|否则|若|如果|当.+时", q, re.ASCII)
            and not re.search(r"哪(?:一)?条条件|什么条件|用什么判断", q)):
        return branch_assignment(q, code, context, previous)
    count = bool(re.search(r"几[个项位]|多少[个项位]|数一数|数量", q))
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
        elif "成员" in q and "set(" in q:
            intent = "members"
        elif "位置" in q or "参数" in q:
            intent = "slots"
        elif "展开" in q or "列表" in q:
            intent = "items"
    elif re.search(r"点号|小数点", q) and re.search("格式|f-string", q, re.I):
        intent = "precision"
    elif re.search(r"第.个实参", q):
        intent = "argument"
    elif re.search(r"(?:最末一?|最后一|第.)项", q) and "列表" in q:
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
        return nested_count(q, code)
    return one(inline_facts(q, lines, intent))
