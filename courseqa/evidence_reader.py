"""Opt-in evidence reader. Keep original retrieval and model settings."""
import re
from dataclasses import dataclass, field

from pydantic import BaseModel

from courseqa.api import AnswerPart, Evidence
from courseqa.corpus import FENCE
from courseqa.coverage import DemoReader, complete
from courseqa.evidence_bindings import missing_operator_evidence, operator_subject
from courseqa.evidence_checks import check_claim, subquestions
from courseqa.evidence_facts import Unresolved, project
from courseqa.evidence_relations import lacks_direction, logic_expression, relation_supported
from courseqa.grounding import Excerpt, Proposal, grounded_answer
from courseqa.local_reader import DRAFT, Reader


class Claim(BaseModel):
    question: str
    explanation: str
    chunk_id: str
    evidence: Evidence


class CheckedPart(AnswerPart):
    claims: list[Claim] | None = None


@dataclass
class Trace:
    calls: list[dict] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)


def code_blocks(excerpts):
    """Only complete, bounded examples. Preserve indentation and never run code."""
    for excerpt in excerpts:
        fence, lines = None, []
        for line in excerpt.text.splitlines():
            mark = FENCE.match(line)
            if fence is None:
                if mark:
                    fence = mark[1]
                    lines = []
            elif mark and mark[1].startswith(fence) and not mark[2].strip():
                quote = "\n".join(lines)
                if quote.strip() and len(quote.encode()) <= 480:
                    yield Proposal(quote, excerpt.chunk_id)
                fence = None
            else:
                lines.append(line)


def code_choices(question, excerpts):
    if not re.search(r"代码|实参|变量|断言|文件名|函数体|读的(?:是)?哪个文件|\b(?:snippet|example|argument|filename)\b",
                     question, re.I):
        return []
    identifiers = set(re.findall(r"[a-zA-Z_][a-zA-Z_0-9]+", question))
    choices = []
    best = 0
    for block in code_blocks(excerpts):
        names = set(re.findall(r"[a-zA-Z_][a-zA-Z_0-9]+", block.answer))
        score = (len(names & identifiers) + ("断言" in question and "assert" in names)
                 + ("文件" in question and "open" in names))
        if score > best:
            best, choices = score, []
        if score and score == best:
            choices.append(block)
    return choices[:2]


def prose(excerpts):
    for e in excerpts:
        fence = False
        for line in e.text.splitlines():
            if FENCE.match(line):
                fence = not fence
            elif not fence and line.strip() and not line.lstrip().startswith("#"):
                yield Proposal(line.strip(), e.chunk_id)


def same_example(text):
    return bool(re.match(
        r"(?:那(?:么)?|接着)?(?:在)?(?:同一个|同一段|同一|上面|前面|这个|该|这一|上述)(?:的)?"
        r"(?:例子|示例|代码|函数|表达式|方法)(?:中|里|内|的)?"
        r"|(?:in )?(?:this|that|the same) (?:example|snippet)\b", text, re.I))


_LOGIC_TIME = re.compile(r"^(?:那(?:么)?|接着|所以)?\s*(?:这时(?:候)?|此时|这(?:种|个)情况下)[\s，,]*")
_LOGIC_RESULT = re.compile(
    r"^(?:那(?:么)?|接着|所以)?[\s，,]*(?:(?:整个|这个|该|原)?表达式|它|其结果|"
    r"(?:最终|又|还)?(?:会不会|是否会?|会)?(?:返回|得到|结果|复用|是(?:原|同一)))")


def follows_claim(question, previous):
    # A reference to the result of the preceding expression inherits its subject.
    # A new expression must be able to select evidence outside the last chunk.
    subject = operator_subject(question)
    if logic_expression(question) or (subject and subject != operator_subject(previous)):
        return False
    if logic_expression(previous):
        if when := _LOGIC_TIME.match(question):
            subject = question[when.end():]
            return not re.match(r"(?:集合|函数|方法|列表)?\s*\x60?[a-zA-Z_]", subject)
        if _LOGIC_RESULT.match(question):
            return True
    if same_example(question) or re.match(r"^(?:那(?:么)?|接着)?(?:它|该参数|此时|这个参数)", question):
        return True
    if not re.match(r"^(?:那(?:么)?)?(?:当|如果|若)", question):
        return False
    # A new conditional question about a different subject must keep its own candidates.
    anchor = re.search(r"[a-zA-Z_]\w*", question, re.ASCII)
    return bool(anchor and re.search(r"\b" + re.escape(anchor[0]) + r"\b", previous, re.ASCII))


def focused_source(q, lines):
    """Require a line about the requested expression, not just a related heading."""
    if "{}" in q and re.search("集合|容器|字典|类型", q):
        matches = [p for p in lines if "{}" in p.answer]
    elif (expr := logic_expression(q)):
        matches = [p for p in lines if " ".join(expr.groups()) in p.answer
                   and re.search(r"evaluat|returns?|yields?", p.answer, re.I)
                   and relation_supported(q, "", p.answer)]
    elif "循环" in q and re.search(r"没有执行|未执行|没有运行", q):
        words = set(re.findall(r"[a-zA-Z_]\w*", q, re.ASCII))
        matches = [p for p in lines if re.search(r"\bskips?\b", p.answer, re.I)
                   and words.intersection(re.findall(r"\b\w+\b", p.answer))]
    else:
        return None
    if len(matches) != 1:
        raise Unresolved
    return matches[0]


class CheckedReader(DemoReader):
    def __init__(self, endpoint, context=None, previous=""):
        super().__init__(endpoint)
        self.decision = "no_proposal"
        self.context = context
        self.previous = previous
        self.fact = None

    def propose(self, question, excerpts):
        lines = tuple(prose(excerpts))
        if missing_operator_evidence(question, lines):
            self.decision = "missing_operator_evidence"
            return None
        try:
            self.fact = project(question, code_blocks(excerpts), lines, self.context, self.previous)
            if self.fact is not None:
                self.explanation = self.fact.value
                return self.fact.source
            focus = focused_source(question, lines)
        except Unresolved:
            self.decision = "ambiguous_source"
            return None
        if focus:
            # The structured reader already handled the supported directions.
            # A fluent draft cannot turn an "only if" into a guarantee.
            if lacks_direction(question, focus.answer):
                self.decision = "insufficient_direction"
                return None
            return super().propose(question, (Excerpt(focus.chunk_id, focus.answer),))
        choices = code_choices(question, excerpts)
        if choices:
            options = {chr(65+i): block for i, block in enumerate(choices)}
            content = "\n".join(f"{k}:\n{v.answer}" for k, v in options.items())
            grammar = 'root ::= "0" | [' + "".join(options) + r'] "|" [^\n\r]{1,110}'
            raw = self.call("draft", DRAFT + "代码块整体算一条证据，只读代码中的明确事实。不要执行代码。",
                            f"讲义\n{content}\n问题：{question}", grammar, 80)
            key, _, self.explanation = raw.partition("|")
            self.explanation = self.explanation.strip()
            return options.get(key) if self.explanation else None

        proposal = super().propose(question, excerpts)
        if not proposal:
            return None
        # Rebind a copied sentence only when its exact verbatim source is unique.
        text = self.explanation
        if len(text.split()) >= 4 and text.isascii() and text not in proposal.answer:
            matches = [option for option in prose(excerpts) if text in option.answer]
            if len(matches) == 1:
                return matches[0]
        return proposal

    def verify(self, question, quote, cited):
        self.explanation = re.sub(r"^1[.、]\s+(?=[\u3400-\u9fff])", "", self.explanation)
        reason = check_claim(question, self.explanation, quote)
        if self.fact is not None:
            if (self.explanation != self.fact.value or self.fact.source != Proposal(quote, cited.chunk_id)):
                self.decision = "fact_mismatch"
                return False
            if reason == "unsupported_number":
                reason = None
        if reason or (not self.fact and not complete(question, quote)):
            self.decision = reason or "incomplete"
            return False
        self.decision = "verify_veto"
        if self.fact is not None:
            # The verifier sees the role of a literal (e.g. a default rather
            # than a test result). Keep the exact public value even on error.
            self.explanation = self.fact.verification_text()
            try:
                if not Reader.verify(self, question, quote, cited):
                    return False
            finally:
                self.explanation = self.fact.value
            self.decision = "accepted"
            return True
        if not Reader.verify(self, question, quote, cited):
            return False
        self.decision = "translation_veto"
        if not self.localize(question, quote, cited):
            return False
        reason = check_claim(question, self.explanation, quote)
        self.decision = reason or "accepted"
        return not reason


def locate(chunk, quote):
    """Reject partial-line matches and ambiguous repeats instead of guessing a location."""
    source, lines = chunk.text.splitlines(), quote.splitlines()
    positions = [i for i in range(len(source)) if source[i:i + len(lines)] == lines]
    if len(positions) != 1 or not lines or "\n".join(lines) != quote:
        return None
    start = chunk.start_line + positions[0]
    if start + len(lines) - 1 > chunk.end_line:
        return None
    return Evidence(source=chunk.source, heading=chunk.heading, start_line=start,
                    end_line=start+len(lines)-1, quote=quote)


def answer_checked(question, chunks, endpoint, trace=None):
    """The top-5 context is shared. Partial answers never leave this boundary."""
    if trace is None:
        trace = Trace()

    def refuse(reason):
        return CheckedPart(question=question, answer=None, citations=[], refused=True, reason=reason)

    if not chunks:
        return refuse("no_hits")
    parts = subquestions(question)
    if not parts:
        return refuse("insufficient")
    excerpts = tuple(Excerpt(key, chunk.text) for key, chunk in chunks.items())
    claims = []
    previous = ""
    premise = None
    for sub in parts:
        context = None
        selected = excerpts
        bound_code = False
        resolved = sub
        if claims and follows_claim(sub, previous):
            last = claims[-1]
            context = Proposal(last.evidence.quote, last.chunk_id)
            selected = tuple(e for e in excerpts if e.chunk_id == last.chunk_id)
            bound_code = context in code_blocks(selected)
            if bound_code:
                # Reuse only the previously cited block. Its original location
                # and exact contents are checked again before a claim is exposed.
                fence = "~" * 4
                selected = (Excerpt(last.chunk_id, f"{fence}\n{context.answer}\n{fence}"),)
            elif (logical := logic_expression(previous)) and not logic_expression(sub):
                resolved = logical.group() + " " + sub
                if premise and not re.search(r"[真假]值|若|如果|假如|当", sub):
                    resolved = f"当 {premise}时，{resolved}"
        reader = CheckedReader(endpoint, context, previous)
        result = grounded_answer(resolved, selected, reader.propose, reader.verify)
        if bound_code and result and result != context:
            result = None
            reader.decision = "context_mismatch"
        trace.calls.extend(reader.calls)
        error = any("error" in c for c in reader.calls)
        evidence = locate(chunks[result.chunk_id], result.answer) if result else None
        decision = "model_error" if error else "bad_location" if result and not evidence else reader.decision
        trace.decisions.append(dict(question=sub, stage=decision, calls=len(reader.calls)))
        if error or not evidence:
            return refuse("model_error" if error else "insufficient")
        claims.append(Claim(question=sub, explanation=reader.explanation, chunk_id=result.chunk_id,
                            evidence=evidence))
        previous = resolved
        premise = reader.fact.premise if reader.fact else None

    # Preserve the singular evidence field only when it supports every claim.
    unique = {(c.chunk_id, c.evidence.start_line, c.evidence.end_line):c.evidence for c in claims}
    part = CheckedPart(question=question, answer="\n".join(e.quote for e in unique.values()),
                       citations=list(dict.fromkeys(c.chunk_id for c in claims)), refused=False,
                       explanation="\n".join(c.explanation for c in claims), claims=claims)
    if len(unique) == 1:
        part.evidence = next(iter(unique.values()))
    return part
