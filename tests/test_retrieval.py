from courseqa.api import COURSE_NOTES
from courseqa.corpus import load_chunks
from courseqa.retrieval import KeywordIndex


def test_retrieval_ranks_relevant_excerpt_first() -> None:
    index = KeywordIndex(load_chunks(COURSE_NOTES))
    hits = index.search("dictionary missing key KeyError")
    assert hits[0].chunk.heading == "Dictionaries and missing keys"
    assert all(hit.score > 0 for hit in hits)
    assert index.search("KEYERROR missing dictionary key", limit=1) == hits[:1]


def test_retrieval_requires_a_matching_term() -> None:
    index = KeywordIndex(load_chunks(COURSE_NOTES))
    assert index.search("What is photosynthesis?") == []
    assert index.search("?!") == []
    assert KeywordIndex(()).search("Python") == []
