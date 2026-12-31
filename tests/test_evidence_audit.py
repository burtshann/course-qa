"""Regression tests for the opt-in cross-claim check and quote audit."""
import pytest
from courseqa.api import Evidence
from courseqa.corpus import Chunk
from courseqa.evidence_reader import CheckedPart, Claim
from courseqa.evidence_scope import apply_scope, conflicting_claim
from evaluation.evidence_score import verify_part, card_key, audit, form

A = Chunk("a.md","A",4,4,"This string is immutable.")
B = Chunk("b.md","B",9,9,"This list is mutable.")
NOTES = {c.chunk_id:c for c in (A,B)}


def claim(q,c,a):
    return Claim(question=q,explanation=a,chunk_id=c.chunk_id,
                 evidence=Evidence(source=c.source,heading=c.heading,start_line=c.start_line,
                                   end_line=c.end_line,quote=c.text))


def example():
    return CheckedPart(question="字符串能改吗？列表能改吗？",answer=A.text+"\n"+B.text,
                       explanation="不能。\n能。",citations=list(NOTES),refused=False,
                       claims=[claim("字符串能改吗？",A,"不能。"),claim("列表能改吗？",B,"能。")])


def test_context_cannot_be_swapped_between_questions():
    p=example()
    assert apply_scope(p) is p
    p.claims[1]=claim("列表能改吗？", A,"不能。")
    assert conflicting_claim(p)==1
    assert apply_scope(p).model_dump(exclude_unset=True)==dict(question=p.question, answer=None,
        refused=True, citations=[], reason="insufficient")


def test_shared_keyword_does_not_override_topic():
    p=example()
    loop=Chunk("flow.md",None,1,1,"The loop has an else clause.")
    p.claims=[claim("循环的 else 呢？",loop,"有。"),claim("异常的 else 呢？",loop,"有。")]
    assert apply_scope(p).refused
    p.claims[1]=claim("异常的 else 呢？",Chunk("other.md",None,8,8,
                      "An exception changes the behavior of else."),"有。")
    assert not apply_scope(p).refused


def test_audit_rebuilds_choices():
    p=example().model_dump(exclude_unset=True)
    verify_part(p,NOTES)
    assert card_key(p) != card_key(dict(p,claims=p["claims"][::-1]))


@pytest.mark.parametrize("module", ["evidence_bindings", "evidence_facts", "evidence_relations"])
def test_scoring_rejects_reader_helper_drift(tmp_path, monkeypatch, module):
    from evaluation import evidence_run, evidence_score

    bench = evidence_run.bench
    source = f"courseqa/{module}.py"
    run = evidence_run.sources()
    bench.save(tmp_path / "generation.json", {"sources": run, "lock": bench.LOCK})
    bench.save(tmp_path / "retrieval.json", {"stats": {"lock": bench.LOCK}})

    # Change one file digest between inference and scoring, leaving the checkout intact.
    original = bench.digest
    monkeypatch.setattr(bench, "digest", lambda path: "0" * 64 if path == bench.ROOT / source else original(path))
    current = evidence_run.sources()
    assert {p for p in run if current[p] != run[p]} == {source}
    with pytest.raises(ValueError, match="run origin"):
        evidence_score.validate(tmp_path)


@pytest.mark.parametrize("field,forged",[
    ("start_line",3),("end_line",7),("source","fake.md"),("heading","Wrong"),("quote","unrelated")
])
def test_rejects_fabricated_claim_metadata(field,forged):
    p=example().model_dump(exclude_unset=True)
    p["claims"][0]["evidence"][field]=forged
    with pytest.raises(ValueError):
        verify_part(p,NOTES)


@pytest.mark.parametrize("fault",["missing","extra","id","partial","explanation","single","leaked"])
def test_detects_broken_envelope(fault):
    p=example().model_dump(exclude_unset=True)
    if fault=="missing": p["claims"].pop()
    if fault=="extra": p["claims"].append(p["claims"][0])
    if fault=="id": p["claims"][0]["chunk_id"]="not-retrieved"
    if fault=="partial": p["answer"]=A.text
    if fault=="explanation": p["explanation"]="invented"
    if fault=="single": p["evidence"]=p["claims"][0]["evidence"]
    if fault=="leaked": p["refused"]=True
    with pytest.raises(ValueError):
        verify_part(p,NOTES)


def test_refuses_stale_review_and_marks_joint_separately():
    p=example().model_dump(exclude_unset=True)
    rows=[dict(id="sample",mode="keyword",q=p["question"],part=p,calls=[],decisions=[],
               answer_ms=1,retrieval_ms=1)]
    cases={"sample":{"reference":"sample","expected":"answer"}}
    blank=form(rows,"hash",cases)
    graded=form(rows,"old",cases)
    graded["grades"][card_key(p)].update(correct=True,supported_by_claims=True,note="checked")
    with pytest.raises(ValueError):
        audit(rows,cases,blank,graded)
    graded["answers_sha256"]="hash"
    row,=audit(rows,cases,blank,graded)
    assert row["joint_support"] and not row["single_support"]
    graded["grades"][card_key(p)]["claims"][0]["evidence"]["quote"]="fabricated"
    # Read fresh rows to avoid sharing mutable objects with the fixture.
    fresh=[dict(rows[0],part=example().model_dump(exclude_unset=True))]
    with pytest.raises(ValueError):
        audit(fresh,cases,form(fresh,"hash",cases),graded)


def test_rounding_tolerance_never_allows_rank_or_material_changes():
    from math import inf, nan, nextafter
    from evaluation.evidence_validate import compare_hits
    hits=[("a",2.0),("b",1.0)]
    assert compare_hits(hits,[("a",nextafter(2.0,inf)),("b",1.0)])>0
    for altered in (hits[::-1],hits[:1],[("a",2.0000000001),("b",1.0)],
                    [("a",nan),("b",1.0)],[("a",inf),("b",1.0)]):
        with pytest.raises(ValueError):
            compare_hits(hits,altered)


def test_anaphoric_followup_cannot_jump_to_a_different_example():
    p=example()
    p.claims[1]=claim("这个例子里变量名是什么？",B,"unrelated")
    assert conflicting_claim(p)==1
    p.claims[1]=claim("这个例子里变量名是什么？",A,"same section")
    assert conflicting_claim(p) is None
    p.claims[1]=claim("示例中列表能修改吗？",B,"new subject")
    assert conflicting_claim(p) is None
