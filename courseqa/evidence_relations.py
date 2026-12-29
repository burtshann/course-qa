"""Check what an English source actually states about an operation, before/after translation."""
import re
import unicodedata

# The unit of support is a sentence, not a word anywhere in the paragraph.
_LOGIC = re.compile(r"\b([a-z_]\w*)\s+(or|and)\s+([a-z_]\w*(?:\[\d+\])?)(?![\w\[])", re.I | re.ASCII)
_RETURN = re.compile(
    r"返回|结果(?:是|为|等于|类型)|得到的是|值是(?:什么|哪)|最终值|求值结果|"
    r"\b(?:returns?|returned|return value|result of|yields?)\b", re.I | re.ASCII)
_IDENTITY = re.compile(
    r"同一(?:个|份)?(?:对象|实例|列表|集合|字典)|对象(?:本身|身份)|原(?:来(?:的)?)?对象|"
    r"(?:新(?:的|建)?|不同的)(?:集合|列表|字典)?对象|复用.{0,8}(?:对象|实例|容器|列表|集合)|"
    r"(?:新建|新创建|原来的)(?:一个)?(?:集合|列表|字典)|内存地址|"
    r"\b(?:object identity|same object|new object|same instance|identical object|id\()", re.I | re.ASCII)
_ID_PROOF = re.compile(
    r"\b(?:same|new|different|distinct|original) (?:object|list|instance|set|dictionary)\b|"
    r"\b(?:share|shares|preserves?) (?:the )?(?:same )?(?:object )?identity\b", re.I)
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
            lines = [s for s in lines if " ".join(logic.groups()) in s]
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
