"""Load Markdown excerpts while retaining their exact source locations."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+?)(?:\s+#+)?\s*$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


@dataclass(frozen=True)
class Chunk:
    source: str
    heading: str | None
    start_line: int
    end_line: int
    text: str

    @property
    def chunk_id(self) -> str:
        return f"{self.source}:{self.start_line}-{self.end_line}"


def sections(lines: list[str]) -> Iterator[tuple[int, int, str | None]]:
    """Yield zero-based, half-open section ranges outside fenced code."""
    heading = None
    start = 0
    open_fence = None
    for index, line in enumerate(lines):
        fence = FENCE.match(line)
        if open_fence is not None:
            if fence and fence[1].startswith(open_fence) and not fence[2].strip():
                open_fence = None
            continue
        if fence:
            open_fence = fence[1]
            continue
        match = HEADING.match(line)
        if match:
            if start < index:
                yield start, index, heading
            start, heading = index, match[1]
    if start < len(lines):
        yield start, len(lines), heading


def load_chunks(root: Path, *, max_lines: int = 30, overlap: int = 5) -> tuple[Chunk, ...]:
    if not 0 <= overlap < max_lines:
        raise ValueError("Require 0 <= overlap < max_lines")
    if not root.is_dir():
        raise ValueError("Course notes directory does not exist")

    resolved_root = root.resolve()
    chunks = []
    for path in sorted(root.rglob("*.md")):
        if not path.is_file() or not path.resolve().is_relative_to(resolved_root):
            continue
        source = path.relative_to(root).as_posix()
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        for start, stop, heading in sections(lines):
            while start < stop:
                finish = min(start + max_lines, stop)
                excerpt = "\n".join(lines[start:finish])
                if excerpt.strip():
                    chunks.append(Chunk(source, heading, start + 1, finish, excerpt))
                if finish == stop:
                    break
                start = finish - overlap
    return tuple(chunks)
