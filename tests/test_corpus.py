from pathlib import Path

import pytest

from courseqa.api import COURSE_NOTES
from courseqa.corpus import load_chunks


def test_corpus_chunks_retain_exact_line_ranges() -> None:
    chunks = load_chunks(COURSE_NOTES)
    assert {chunk.source for chunk in chunks} == {
        "01-values.md", "02-collections.md", "03-control-flow.md", "04-functions.md",
    }
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert chunks == load_chunks(COURSE_NOTES)
    for chunk in chunks:
        lines = (COURSE_NOTES / chunk.source).read_text(encoding="utf-8").splitlines()
        assert chunk.text == "\n".join(lines[chunk.start_line - 1:chunk.end_line])


def test_long_sections_have_bounded_overlapping_windows() -> None:
    chunks = load_chunks(COURSE_NOTES, max_lines=6, overlap=2)
    assert all(chunk.end_line - chunk.start_line < 6 for chunk in chunks)
    aliases = [chunk for chunk in chunks if chunk.heading == "Lists, aliasing, and copies"]
    assert len(aliases) >= 2
    assert aliases[1].start_line == aliases[0].end_line - 1


def test_hash_in_code_fence_is_not_a_heading(tmp_path: Path) -> None:
    (tmp_path / "lesson.md").write_text(
        "# Python comments\n```python\n# example comment\npass\n```\n## Next\nText\n",
        encoding="utf-8",
    )
    chunks = load_chunks(tmp_path)
    assert [chunk.heading for chunk in chunks] == ["Python comments", "Next"]
    assert "# example comment" in chunks[0].text


@pytest.mark.parametrize("max_lines,overlap", [(0, 0), (2, 2), (2, -1)])
def test_invalid_window_settings(max_lines: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        load_chunks(COURSE_NOTES, max_lines=max_lines, overlap=overlap)
