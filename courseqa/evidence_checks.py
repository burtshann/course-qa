"""Conservative checks for the opt-in CPU reader. No access to evaluation data."""
import re
import unicodedata

from courseqa.evidence_bindings import bound_claim
from courseqa.evidence_relations import relation_supported

# These relations need their own evidence. Describing operands alone is insufficient.
_RELATIONS = (
    (r"(?:没(?:有)?|不|未)传(?:入)?\s*[A-Za-z_]|省略\s*[A-Za-z_]|(?:默认|缺省)(?:行为|情况下)|"
     r"\b(?:if omitted|by default|without specifying)\b",
     r"\b(?:by default|omitted|if unspecified|when not (?:supplied|provided)|defaults? to)\b"),
    (r"优先级|运算顺序|运算次序|\bprecedence\b", r"\bprecedence\b|evaluated (?:before|after)|order of operations"),
    (r"带标签|标签(?:语法|跳转|循环)|\blabel(?:led|ed|s)?\b", r"\blabel(?:led|ed|s)?\b"),
    (r"特殊方法|魔术方法|双下划线方法|dunder", r"__\w+__|special methods?|dunder"),
    (r"浮点|浮点型|\bfloat\b", r"\bfloat(?:ing)?\b"),
    (r"深(?:拷贝|复制)|\bdeep\s*copy\b", r"\bdeep\s*copy\b"),
    (r"分块读|分块加载|分批读|\bchunked\b", r"\bchunks?\b|read\(\s*\d+"),
)
_LEAK = re.compile(r"(?:^|[\s。.!！?？,，;；])(?:[A-Z]|0)\s*\|")
_IDENTIFIER = re.compile(r"(?<![a-zA-Z_])__[A-Za-z_][A-Za-z0-9_]*__(?!\w)", re.ASCII)
_NUMBER = re.compile(r"(?<![\w.])-?[0-9]+(?:\.[0-9]+)?(?!\w)", re.ASCII)


def check_claim(question, answer, quote):
    """Return a rejection reason, or None. Passing never replaces the model check."""
    answer = unicodedata.normalize("NFKC", answer).strip()
    if not answer or _LEAK.search(answer) or "\n" in answer or "\r" in answer:
        return "invalid_format"
    if not bound_claim(question, answer, quote) or not relation_supported(question, answer, quote):
        return "missing_relation"
    for need, proof in _RELATIONS:
        if re.search(need, question + "\n" + answer, re.I) and not re.search(proof, quote, re.I):
            return "missing_relation"
    if any(token not in quote for token in _IDENTIFIER.findall(answer)):
        return "unknown_identifier"
    if not set(_NUMBER.findall(answer)) <= set(_NUMBER.findall(quote)):
        return "unsupported_number"
    # An affirmative recommendation to widen scope contradicts a narrow constraint.
    narrow = re.search(r"\b(?:narrow(?:est)?|specific|restricted|limited)\b", quote, re.I)
    widening = re.search(r"放宽|扩大|更宽|宽泛|尽可能广|越广|所有异常|\b(?:widen|broaden|broadest|catch all)\b", answer, re.I)
    if narrow and widening:
        negated = re.search(r"(?:不|勿|避免|禁止|不能|do not|never)[^，。；,.!]{0,8}$",
                            answer[:widening.start()], re.I)
        if not negated:
            return "reversed_scope"
    return None


# Keep quoted literals together. A trailing punctuation mark alone is not a second request.
_SEGMENT = re.compile(
    r'''`[^`\n]*`|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|“[^”\n]*”|'''
    r"(?P<end>[?？;；\n]+|[，,]\s*(?=顺便|另外请|同时请|再请|并请))|[^\n]"
)
_PARALLEL = re.compile(
    r"^([^，,；;？?。]{1,60}?)(?:和|与|及)([^，,；;？?。]{1,60}?)"
    r"(?:各自|分别|各)((?:在|是|要|用|有|如何|怎么|何时|需要).+?)[?？]?$"
)


def subquestions(question):
    """Only split explicit requests. Never pass a partial plan on overflow."""
    groups, current = [], []
    for match in _SEGMENT.finditer(question):
        token = match.group()
        if match.lastgroup == "end":
            if token[0] in "?？":
                current.append(token[0])
            text = "".join(current).strip()
            if text:
                groups.append(text)
            current = []
        else:
            current.append(token)
    if tail := "".join(current).strip():
        if (groups and re.fullmatch(r"只数(?:明写|列出|写出)的[\u3400-\u9fff]{1,5}[。.]?", tail)
                and re.search(r"几[个项]|多少", groups[-1])):
            groups[-1] += tail
        else:
            groups.append(tail)
    if len(groups) == 1 and (pair := _PARALLEL.fullmatch(question.strip())):
        left, right, request = pair.groups()
        groups = [subject + request + "？" for subject in (left, right)]
    return groups if 1 < len(groups) <= 4 else [question] if len(groups) <= 1 else []
