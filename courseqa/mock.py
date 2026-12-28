"""Small deterministic simulation. Never loads evaluation questions or gold answers."""
import re
from hashlib import blake2s

from courseqa.grounding import Excerpt, Proposal
from courseqa.retrieval import tokenize

# Concept groups simulate a few paraphrases. Unknown words remain distinct.
_GROUPS = (
    "list lists", "default defaults omitted", "argument arguments", "call calls invocation invocations",
    "fresh independent separate new", "defined define definition",
    "test tests", "run runs", "iteration iterations iterated",
    "allocate allocating create creates", "preserve persist retain shared reuse",
    "file files document documents", "close closes closed closing cleanup release",
    "fail fails failed error errors", "read reading", "manager managers",
    "string strings", "original unchanged intact", "change alter modify changing write mutations mutation",
    "set sets", "tuple tuples", "dictionary dictionaries dict", "key keys",
    "absent missing", "returns return", "stop endpoint", "loop loops",
    "exceptions exception", "raises raise", "indexing index", "slice slicing",
    "skip skips", "exits exit ends", "branch branches", "rounds round",
    "distinct unique", "evaluates evaluated evaluate", "item items",
)
_ALIAS = {word: group.split()[0] for group in _GROUPS for word in group.split()}
_FILLER = set(("python please explain tell me my us use using pattern example give show "
               "produce gives result get want each inside current outside opened even automatically "
               "happens construct via if its there also have need s differ expression").split())
_ZH = {
    "默认参数": "default argument", "默认": "default", "列表": "list",
    "可变": "mutable", "函数": "function", "调用": "call", "保留": "preserve",
    "修改": "change", "新建": "allocate fresh", "每次": "each", "新": "fresh",
    "上下文管理器": "context manager", "关闭": "close", "文件": "file",
    "读取": "reading", "失败": "fails", "空集合": "empty set", "创建": "create",
    "字典": "dictionary", "字符串": "string", "切片": "slice", "不可变": "immutable",
    "循环": "loop", "跳过": "skip", "返回": "return", "元组": "tuple",
    "为什么": "", "什么时候": "", "怎么": "", "如何": "", "是否": "", "什么": "",
    "会": "", "能": "", "吗": "", "的": "", "时": "", "还": "", "也": "", "是": "",
}
_ZH_TERMS = re.compile("|".join(sorted(_ZH, key=len, reverse=True)))


def terms(text: str) -> set[str]:
    normalized = _ZH_TERMS.sub(lambda m: " " + _ZH[m[0]] + " ", text)
    normalized = re.sub(r"\bstart(?:s|ing)? with\b", " ", normalized, flags=re.I)
    return {_ALIAS.get(t, t) for t in tokenize(normalized) if t not in _FILLER}


class MockEmbeddings:
    """Hashed binary concept vectors, deliberately local and reproducible."""
    def embed(self, texts: list[str]) -> list[list[float]]:
        result = []
        for text in texts:
            vec = [0.0] * 2049
            for term in terms(text):
                key = blake2s(term.encode(), digest_size=2).digest()
                vec[int.from_bytes(key, "big") % 2048] = 1.0
            if not any(vec):
                vec[-1] = 1.0
            result.append(vec)
        return result


def paragraphs(text: str):
    for paragraph in text.split("\n\n"):
        if paragraph.strip() and not paragraph.startswith(("#", "```", "~~~")):
            yield paragraph.strip()


def propose(question: str, excerpts: tuple[Excerpt, ...]) -> Proposal | None:
    """Extract the paragraph with the most shared concepts, breaking ties by rank."""
    query = terms(question)
    best, proposal = 0, None
    for excerpt in excerpts:
        for paragraph in paragraphs(excerpt.text):
            score = len(query & terms(paragraph))
            if score > best:
                best, proposal = score, Proposal(paragraph, excerpt.chunk_id)
    return proposal


def verify(question: str, quote: str, cited: Excerpt) -> bool:
    """Conservative coverage heuristic, not a semantic entailment model."""
    query = terms(question)
    if not query or quote not in paragraphs(cited.text):
        return False
    if re.search(r"[?？].*\w|[;；]", question, re.DOTALL):
        return False
    support = terms(quote)
    # A heading can identify the topic but cannot by itself support an answer.
    if not query & support:
        return False
    heading = cited.text.splitlines()[0]
    context = support | (terms(heading) if heading.startswith("#") else set())
    # Only allow example identifiers from an immediately following code block.
    # Never use neighboring prose as an extra, uncited claim.
    tail = cited.text.partition(quote)[2].lstrip()
    if tail.startswith("```python\n"):
        code = tail.split("\n", 1)[1].partition("```")[0]
        names = set(re.findall(r"\b[a-zA-Z_]\w*\b", code))
        for name in names:
            if re.search(r"\b" + re.escape(name) + r"\b", question):
                context.update(terms(name))
        if {"none", "default"} <= support and "=None" in code:
            context.add("sentinel")
        # A failed operation has not returned normally. Bind the operation
        # to both the quoted action and the qualified call in the example.
        failure = re.search(r"\bfails? before (\w+\.(\w+))(?:\(\))? returns?\b",
                            question, re.I)
        if failure and "fail" in support and failure[1] + "(" in code:
            if terms(failure[2]) & support:
                context.update({"before", "returns"})
    return query <= context and (len(query & support) >= 2 or query <= {
        "enumerate", "finally", "append", "extend", "isinstance", "break", "continue",
        "range", "keyerror", "immutable", "unpacking", "slice",
    })
