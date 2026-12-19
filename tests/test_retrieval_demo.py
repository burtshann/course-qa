from evaluation.retrieval_demo import covers, exact_source, load_cases, run


def test_all_gold_spans_and_case_ids_are_valid():
    cases = load_cases()
    assert len(cases) == 30
    assert sum(c["evidence"] is not None for c in cases) == 20


def test_evidence_must_have_correct_file_and_cover_full_interval():
    g = {"source": "04-functions.md", "start_line": 9, "end_line": 16}
    assert covers({**g, "start_line": 7}, g)
    assert not covers({**g, "source": "01-values.md"}, g)
    assert not covers({**g, "end_line": 12}, g)


def test_exact_source_rejects_modified_excerpt():
    assert not exact_source({"source": "04-functions.md", "start_line": 5, "end_line": 5, "text": "Not from notes."})


def test_benchmark_reproduces_supported_evidence_and_lexical_overlap_failure():
    result = run()
    rows = {r["id"]: r for r in result["records"]}
    assert rows["Q17"]["evidence_rank_top5"] == 1
    assert rows["Q22"]["hit_count"] == 0
    assert rows["Q24"]["hit_count"] > 0 and rows["Q24"]["evidence_rank_top5"] is None
    assert result["returned_excerpts_matching_source"] == result["returned_excerpt_count"]
