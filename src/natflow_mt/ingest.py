"""Markdown-only input loader and structure-aware semantic chunker.

Designed to consume clean Markdown produced by upstream document parsers
such as MinerU, Marker, Docling, or Pandoc.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TextChunk:
    id: str
    title: str
    text: str
    is_continuation: bool = False


_HEADING_RE = re.compile(r"^#{1,6}\s+\S")


def _word_count(text: str) -> int:
    return len(text.split())


def split_markdown_blocks(markdown: str) -> list[str]:
    """Split Markdown into atomic blocks without breaking fenced code, $$ math, or tables."""
    lines = markdown.replace("\r\n", "\n").splitlines()
    blocks: list[str] = []
    buf: list[str] = []
    in_fence = False
    fence_char = ""
    in_math = False

    def flush() -> None:
        if buf:
            text = "\n".join(buf).strip()
            if text:
                blocks.append(text)
            buf.clear()

    for line in lines:
        stripped = line.strip()

        # Track fenced code blocks (``` or ~~~)
        if not in_math and (stripped.startswith("```") or stripped.startswith("~~~")):
            marker = stripped[:3]
            if not in_fence:
                if buf and not buf[-1].strip():
                    flush()
                in_fence = True
                fence_char = marker
                buf.append(line)
                continue
            if marker == fence_char:
                buf.append(line)
                in_fence = False
                fence_char = ""
                flush()
                continue

        if in_fence:
            buf.append(line)
            continue

        # Track multi-line display math blocks ($$ ... $$)
        if stripped == "$$":
            if not in_math:
                in_math = True
                buf.append(line)
                continue
            buf.append(line)
            in_math = False
            flush()
            continue

        if in_math:
            buf.append(line)
            continue

        # Blank line separates normal blocks
        if not stripped:
            flush()
            continue

        # Headings always start a fresh block
        if _HEADING_RE.match(stripped):
            flush()
            blocks.append(line.strip())
            continue

        buf.append(line)

    flush()
    return blocks


def semantic_chunk_markdown(
    markdown: str,
    *,
    target_words: int = 650,
    max_words: int = 900,
) -> list[TextChunk]:
    """Group Markdown blocks into heading-aligned semantic chunks without splitting math/tables/code."""
    normalized = markdown.replace("\r\n", "\n").strip()
    if not normalized:
        raise ValueError("Input Markdown is empty.")

    raw_blocks = split_markdown_blocks(normalized)
    if not raw_blocks:
        raise ValueError("Input Markdown contains no translatable content.")

    # Only split oversized plain-text paragraphs (never split code, display math, or tables)
    blocks: list[str] = []
    for blk in raw_blocks:
        is_protected = (
            blk.startswith("```")
            or blk.startswith("~~~")
            or blk.startswith("$$")
            or (blk.startswith("|") and "\n|" in blk)
        )
        if is_protected or _word_count(blk) <= max_words:
            blocks.append(blk)
        else:
            sents = re.split(r"(?<=[.!?。！？])\s+", blk)
            sbuf: list[str] = []
            sw_sum = 0
            for s in sents:
                sw = _word_count(s)
                if sbuf and sw_sum + sw > target_words:
                    blocks.append(" ".join(sbuf))
                    sbuf = [s]
                    sw_sum = sw
                else:
                    sbuf.append(s)
                    sw_sum += sw
            if sbuf:
                blocks.append(" ".join(sbuf))

    chunks: list[TextChunk] = []
    cur: list[str] = []
    cur_words = 0

    def flush() -> None:
        nonlocal cur, cur_words
        if not cur:
            return
        idx = len(chunks) + 1
        first_line = cur[0].splitlines()[0].strip()[:80]
        chunks.append(
            TextChunk(
                id=f"chunk{idx}",
                title=first_line,
                text="\n\n".join(cur),
                is_continuation=False,
            )
        )
        cur = []
        cur_words = 0

    for blk in blocks:
        bw = _word_count(blk)
        is_heading = bool(_HEADING_RE.match(blk))

        # Prefer clean split right before a Markdown heading once current chunk has enough mass
        if cur and is_heading and cur_words >= max(180, int(target_words * 0.5)):
            flush()
            cur = [blk]
            cur_words = bw
            continue

        if cur and cur_words + bw > max_words:
            # Avoid leaving a dangling heading at the very end of the previous chunk
            if len(cur) > 1 and _HEADING_RE.match(cur[-1]):
                dangling = cur.pop()
                flush()
                cur = [dangling, blk]
                cur_words = _word_count(dangling) + bw
            else:
                flush()
                cur = [blk]
                cur_words = bw
            continue

        cur.append(blk)
        cur_words += bw

    if cur:
        flush()

    for i in range(1, len(chunks)):
        first_line = chunks[i].text.splitlines()[0].strip()
        if not _HEADING_RE.match(first_line):
            chunks[i].is_continuation = True

    return chunks


def load_markdown_input(
    input_spec: str,
    *,
    chunk_words: int = 650,
) -> tuple[list[TextChunk], str]:
    """Load and chunk Markdown from a .md/.markdown file or stdin ('-')."""
    if input_spec == "-":
        raw = sys.stdin.read()
        chunks = semantic_chunk_markdown(
            raw, target_words=chunk_words, max_words=int(chunk_words * 1.4)
        )
        return chunks, "stdin.md"

    path = Path(input_spec).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Input Markdown file not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in {".md", ".markdown"}:
        raise ValueError(
            f"Unsupported input format {suffix!r}. natflow-mt only accepts Markdown (.md/.markdown) "
            "or stdin ('-'). Please parse PDF/DOCX/EPUB into Markdown first (e.g., via MinerU)."
        )

    raw = path.read_text(encoding="utf-8")
    chunks = semantic_chunk_markdown(
        raw, target_words=chunk_words, max_words=int(chunk_words * 1.4)
    )
    return chunks, path.name
