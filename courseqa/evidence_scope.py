"""Final cross-claim checks. No extra retrieval, generation or re-ranking."""
import re

from courseqa.evidence_reader import CheckedPart, answer_checked, same_example

# The same keyword (for example 'else') can have unrelated meanings in different
# contexts. Guard explicit subject contrasts without requiring literal translations.
_SUBJECTS = {
    "loop": r"循环|\b(?:loops?|iterations?)\b",
    "exception": r"异常|\b(?:exceptions?|try|except|finally)\b",
    "function": r"函数|\b(?:functions?|def)\b",
    "list": r"列表|\blists?\b",
    "tuple": r"元组|\btuples?\b",
    "dictionary": r"字典|\b(?:dict|dictionaries|dictionary)\b",
    "string": r"字符串|\bstrings?\b",
    "set": r"集合|\bsets?\b",
    "file": r"文件|\b(?:files?|open)\b",
}


def subjects(text):
    return {name for name,pattern in _SUBJECTS.items() if re.search(pattern,text,re.I|re.ASCII)}


def conflicting_claim(part):
    """Only veto explicit substitutions. An unknown topic is not a positive match."""
    if not part.claims or len(part.claims)<2:
        return None
    topics = [subjects(c.question) for c in part.claims]
    all_topics = set().union(*topics)
    for n,(claim,requested) in enumerate(zip(part.claims,topics)):
        follows = same_example(claim.question) or (
            not requested and re.match(r"(?:在)?(?:例子|示例|代码)(?:中|里|内)", claim.question))
        if n and follows and claim.chunk_id != part.claims[n-1].chunk_id:
            return n
        if not requested:
            continue
        actual = subjects(claim.evidence.quote)
        if not (requested & actual) and actual & (all_topics - requested):
            return n
    return None


def apply_scope(part):
    """Return a new refusal without any of the draft payload on a scope mismatch."""
    if conflicting_claim(part) is None:
        return part
    return CheckedPart(question=part.question,answer=None,citations=[],refused=True,reason="insufficient")


def answer_for_demo(question,chunks,endpoint):
    return apply_scope(answer_checked(question,chunks,endpoint))
