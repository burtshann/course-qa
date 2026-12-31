"""Bind a question to the predicate of the same expression in one cited line."""
import re

NAME = r"[A-Za-z_][a-zA-Z_0-9]*"
_SYMBOL = r"(?:<<|>>|//|\*\*|[&|^+*/%@-])"
_BINARY = re.compile(rf"(?<![\w.])({NAME})\s*({_SYMBOL})\s*({NAME})(?![\w.])", re.ASCII)
_STRING = r"""(?:"[^"\\\r\n]{1,64}"|'[^'\\\r\n]{1,64}')"""
_CALL = re.compile(rf"(?<![\w.])({NAME})\(\s*({_STRING})\s*\)", re.ASCII)
_EXCEPTION = re.compile(r"\b[A-Z][a-zA-Z0-9_]*(?:Error|Exception)\b", re.ASCII)
_OPERATIONS = {"intersection": "交集", "union": "并集",
               "symmetric difference": "对称差集", "difference": "差集"}
_DEFINITION = re.compile(r"集合|交集|并集|差集|操作|运算|含义|意思|表示|对应|换成|改成|写成")
_OP_NAMES = "|".join(map(re.escape, _OPERATIONS))
_OP_LABEL = re.compile(rf"\b(?:{_OP_NAMES})\b|{'|'.join(_OPERATIONS.values())}", re.ASCII | re.I)
_OBJECT = re.compile(
    r"复用|重用|同一(?:个)?(?:对象|实例|集合)|新建|新创建|新对象|新的?集合|内存地址|对象身份|原对象|"
    r"\b(?:reuse[sd]?|same (?:object|set)|new (?:object|set)|identity)\b", re.I | re.ASCII)
_QUOTED = re.compile(r'''(?:'(?:\\.|[^'\\\n])*'|"(?:\\.|[^"\\\n])*")''')


def _operator_text(q):
    """Retain quoted expressions but ignore strings passed as literal arguments."""
    def unquote(m):
        if m.string[:m.start()].rstrip().endswith(("(", ",", "[")):
            return " "
        value = m[0][1:-1].strip()
        return value if _BINARY.fullmatch(value) or re.fullmatch(_SYMBOL, value) else " "

    return _QUOTED.sub(unquote, q.replace(chr(96), ""))


def operator_subject(q):
    """None is outside this guard. An empty tuple means no unique complete subject."""
    text = _operator_text(q)
    symbols = re.findall(_SYMBOL, text)
    if not symbols:
        return None
    matches = list(_BINARY.finditer(text))
    if not any(s in ("&", "|", "^") for s in symbols):
        # Keep prose such as f-string and numeric examples out of this reader.
        if not matches:
            return None
        if not _DEFINITION.search(text) and all(m[2] == "-" and " " not in m[0] for m in matches):
            return None
    if len(matches) != 1 or len(symbols) != 1:
        return ()
    return matches[0].groups()


def missing_operator_evidence(q, lines):
    """Do not let an unrecognized operator fall through to a free-form draft."""
    subject = operator_subject(q)
    if subject is None:
        return False
    if not subject:
        return True
    rule = identity_predicates if _OBJECT.search(q) else operations
    proofs = [(line, meaning) for line in lines for meaning in rule(line.answer, subject)]
    return len(proofs) != 1


def identity_predicates(text, operands):
    """A definition does not establish allocation or object identity."""
    left, _, right = operands
    rule = (rf"(?:The (?:{_OP_NAMES}) )?{_BINARY.pattern} "
            rf"((?:creates|returns|produces) a new (?:set|object)|"
            rf"returns the same (?:set|object) as (?:{left}|{right}))\.")
    for sentence in re.split(r"(?<=[.!?])\s+", text.replace(chr(96), "")):
        m = re.fullmatch(rule, sentence)
        if m and m.group(1, 2, 3) == operands:
            yield m[4]


def operation_request(q):
    """Only the name of one operation. Reject mismatched operand declarations."""
    match = _BINARY.search(q)
    if not match:
        return None
    left, op, right = match.groups()
    prefix = re.fullmatch(
        rf"(?:在|对于|对)?(?:集合\s*)?(?:({NAME})\s*(?:与|和|、)\s*({NAME})\s*)?"
        r"(?:[，,]\s*)?(?:做|执行|计算|表达式|运算|(?:若|如果|假如)?(?:写成|改成|换成))?\s*", q[:match.start()])
    if not prefix or prefix[1] and prefix.groups() != (left, right):
        return None
    if not re.fullmatch(
            r"\s*(?:又)?(?:计算|表示|对应|得到|执行)?的?是?(?:什么|哪一?种)"
            r"(?:集合)?(?:操作|运算)(?:的结果)?[？?]?", q[match.end():]):
        return None
    return left, op, right


def exception_request(q):
    """Keep quoted literal contents intact, including case and spaces."""
    m = _CALL.search(q)
    if not m or not re.fullmatch(r"(?:(?:讲义|示例|例子|笔记)(?:里|中)?[，,]?)?\s*(?:调用|执行)?\s*", q[:m.start()]):
        return None
    if not re.fullmatch(r"\s*(?:时)?(?:会)?(?:触发|引发|抛出|产生|报)的?是?(?:什么|哪一?种|哪个)"
                        r"(?:异常|错误)(?:类名|类型|名称)?[？?]?", q[m.end():]):
        return None
    return m[1], m[2][1:-1]


def operations(text, operands):
    """Read one positive predicate, including a coordinated second operation."""
    left, _, right = operands
    prefix = rf"(?:With sets \x60{left}\x60 and \x60{right}\x60, )?"
    clause = rf"\x60{_BINARY.pattern}\x60 computes (?:their |the )({_OP_NAMES})"
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if not re.fullmatch(prefix + clause + "(?: and " + clause + r")?\.", sentence):
            continue
        for m in re.finditer(clause, sentence):
            if m.group(1, 2, 3) == operands:
                yield _OPERATIONS[m[4]]


def exceptions(text, call):
    rule = (r"\x60" + _CALL.pattern + r"\x60 raises \x60(" + _EXCEPTION.pattern +
            r")\x60(?: because [a-zA-Z ]+)?\.")
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        m = re.fullmatch(rule, sentence)
        if m and (m[1], m[2][1:-1]) == call:
            yield m[3]


def bound_claim(q, answer, quote):
    """Check extracted values and free drafts before and after localization."""
    text = q.replace(chr(96), "").strip()
    subject = operator_subject(text)
    if subject is not None:
        if not subject:
            return False
        if _OBJECT.search(text + "\n" + answer) and len(list(identity_predicates(quote, subject))) != 1:
            return False
        stated = set(operations(quote, subject))
        claims = {_OPERATIONS.get(name.lower(), name) for name in _OP_LABEL.findall(answer)}
        if (claims or re.search("操作|运算|含义|表示|意思", text)) and (len(stated) != 1 or claims != stated):
            return False
        if claims and re.search(r"不是|并非|不表示|不对应|\bnot\b", answer, re.ASCII | re.I):
            return False
        if any(m.groups() != subject for m in _BINARY.finditer(answer)):
            return False
    calls = list(_CALL.finditer(text))
    if len(calls) == 1 and ("异常" in text or "错误" in text or _EXCEPTION.search(answer)):
        c = calls[0]
        stated = set(exceptions(quote, (c[1], c[2][1:-1])))
        if len(stated) != 1 or set(_EXCEPTION.findall(answer)) != stated:
            return False
    return True
