"""Local answer boundary. Evidence judgment is supplied independently of the draft."""
import logging
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Excerpt:
    chunk_id: str
    text: str


@dataclass(frozen=True)
class Proposal:
    answer: str
    chunk_id: str


Proposer = Callable[[str, tuple[Excerpt, ...]], Proposal | None]
Verifier = Callable[[str, str, Excerpt], bool]
_LOG = logging.getLogger(__name__)


def grounded_answer(question: str, excerpts: tuple[Excerpt, ...],
                    propose: Proposer, verify: Verifier) -> Proposal | None:
    if not excerpts:
        return None
    by_id = {item.chunk_id: item for item in excerpts}
    try:
        draft = propose(question, excerpts)
        if (not isinstance(draft, Proposal) or not isinstance(draft.answer, str)
                or not isinstance(draft.chunk_id, str)):
            return None
        quote = draft.answer.strip()
        cited = by_id.get(draft.chunk_id)
        if not quote or cited is None or quote not in cited.text:
            return None
        if verify(question, quote, cited) is True:
            return Proposal(quote, cited.chunk_id)
    except Exception as exc:
        # Adapter-specific SDK exceptions must not cancel the other questions.
        # Avoid logging the question, generated text or provider error message.
        _LOG.warning("Answer provider unavailable: %s", type(exc).__name__)
        return None
    return None


def no_proposal(question: str, excerpts: tuple[Excerpt, ...]) -> None:
    return None


def no_verification(question: str, quote: str, cited: Excerpt) -> bool:
    return False
