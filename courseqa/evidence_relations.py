"""Check what an English source actually states about an operation, before/after translation."""
import re
import unicodedata

# The unit of support is a sentence, not a word anywhere in the paragraph.
_LOGIC = re.compile(r"\b([a-z_]\w*)\s+(or|and)\s+([a-z_]\w*(?:\[\d+\])?)(?![\w\[])", re.I | re.ASCII)
POLAR_MODAL = re.compile(r"需要不需要|需不需要|需不需|要不要|用不用|会不会")
_RETURN = re.compile(
    r"返回|结果(?:是|为|等于|类型)|得到的是|值是(?:什么|哪)|最终值|求值结果|"
    r"\b(?:returns?|returned|return value|result of|yields?)\b", re.I | re.ASCII)
_IDENTITY = re.compile(
    r"同一(?:个|份)?(?:对象|实例|列表|集合|字典)|对象(?:本身|身份)|原(?:来(?:的)?)?对象|"
    r"(?:新(?:的|建)?|不同的)(?:集合|列表|字典)?对象|复用.{0,8}(?:对象|实例|容器|列表|集合)|"
    r"(?:新建|新创建|原来的)(?:一个)?(?:集合|列表|字典)|内存地址|"
    r"\b(?:object identity|same object|new object|same instance|identical object|id\()", re.I | re.ASCII)
_OBJECT_KIND = r"\b(?:same|new|different|distinct|original) (?:object|list|instance|set|dictionary)\b"
_ID_PROOF = re.compile(
    _OBJECT_KIND + r"|\b(?:share|shares|preserves?) (?:the )?(?:same )?(?:object )?identity\b", re.I)
_MOD = re.compile(r"取余|求余|余数|百分号|%|\b(?:modulo|remainder)\b", re.I)
_SIGN = re.compile(r"符号|正负|谁决定|由.{0,12}决定|\bsign\b", re.I)
_NEGATIVE = re.compile(r"-\s*\d+|负数|负的|\bnegative\b", re.I)


def logic_expression(text):
    """Match operand names as well as the operator. Never infer a result from short-circuiting."""
    return _LOGIC.search(text.replace(chr(96), ""))


def required_truth(expr, quote):
    """Read an explicit prerequisite for this exact expression and right operand."""
    left, op, right = expr.groups()
    subject = r"\s+".join(map(re.escape, (left, op, right)))
    target = re.escape(right)
    if "[" in right:
        target = rf"(?:{target}|the indexing operation)"
    condition = (rf"(?:[Tt]he expression )?{subject}\s+evaluates\s+{target}"
                 rf"\s+only if\s+{re.escape(left)}\s+is\s+(truthy|falsey|falsy)")
    sentences = re.split(r"[.!?;](?:\s+|$)|\n", quote.replace(chr(96), ""))
    matches = [m[1] for s in sentences if (m := re.fullmatch(condition, s.strip()))]
    if len(matches) != 1:
        return None
    return "真" if matches[0] == "truthy" else "假"


def _text(text):
    return unicodedata.normalize("NFKC", text).replace(chr(96), "").lower()


def _states_result(sentences, subject):
    # Do not borrow a second predicate from an unrelated subject in the same sentence.
    name = r"(?<!\w)" + re.escape(subject) + r"(?!\w)"
    predicate = (name + r"(?: operator)?\s+(?:always |sometimes )?(?:returns?|yields?)\b"
                 + r"|\bresult of (?:the expression )?" + name + r"\s+is\b")
    return any(re.search(predicate, s, re.ASCII) for s in sentences)


def lacks_direction(question, quote):
    """A remaining yes/no question cannot use an only-if as a sufficient condition."""
    expr = logic_expression(question)
    if not expr:
        return False
    text = quote.replace(chr(96), "")
    sentences = re.split(r"[.!?;](?:\s+|$)|\n", text)
    subject = " ".join(expr.groups())
    if _RETURN.search(question) and _states_result(sentences, subject):
        return False
    if required_truth(expr, quote):
        return True
    # Unknown or contradictory prerequisites must not admit a yes/no guess.
    yes_no = POLAR_MODAL.search(question) or re.search(
        r"是否|能否|吗|保证|必定|一定|\b(?:will|does|must)\b", question, re.I | re.ASCII)
    return bool(yes_no and any(subject in s and "only if" in s for s in sentences))


def relation_supported(question, answer, quote):
    question, answer, quote = map(_text, (question, answer, quote))
    sentences = re.split(r"[.!?;](?:\s+|$)|\n", quote)
    combined = question + "\n" + answer
    logic = logic_expression(question)
    if _RETURN.search(combined):
        if logic and not _states_result(sentences, " ".join(logic.groups())):
            return False
        if not logic:
            for name, label in (("or", "逻辑或"), ("and", "逻辑与")):
                if (label in question or re.search(r"\b" + name + r"\b\s*(?:运算|表达式|的?返回)", question, re.ASCII)):
                    if not _states_result(sentences, name):
                        return False
    if _IDENTITY.search(combined):
        # The same passage may also talk about an unrelated copy or alias.
        lines = [s for s in sentences if _ID_PROOF.search(s)]
        if logic:
            # Neither a nearby alias nor a separate copy predicate establishes
            # identity for this expression, even in the very same sentence.
            subject = r"(?<![\w.])" + re.escape(" ".join(logic.groups()))
            predicate = r"\s+(?:(?:always|sometimes) )?(?:returns?|yields?) (?:the |a |an )?"
            lines = [s for s in lines if re.search(subject + predicate + _OBJECT_KIND, s, re.ASCII)]
        if "交集" in question or "&" in question:
            lines = [s for s in lines if "&" in s or "intersection" in s]
        if "并集" in question or "|" in question:
            lines = [s for s in lines if "|" in s or "union" in s]
        if not lines:
            return False
    if _MOD.search(question):
        lines = [s for s in sentences if _MOD.search(s)]
        if _SIGN.search(combined):
            if not any(re.search(r"\bsign\b", s) for s in lines):
                return False
        elif _NEGATIVE.search(question) and not any(_NEGATIVE.search(s) for s in lines):
            return False
    return True
