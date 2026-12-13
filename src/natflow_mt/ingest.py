"""Flexible input loaders (TXT, MD, JSON chunk manifest, PDF pages/chapters) and semantic chunker."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class TextChunk:
    id: str
    title: str
    text: str
    is_continuation: bool = False


def parse_page_range(spec: str, total_pages: int) -> tuple[int, int]:
    """Parse 1-based inclusive page range '23-30' or single page '23'."""
    s = spec.strip()
    if "-" in s:
        a_str, b_str = s.split("-", 1)
        start, end = int(a_str.strip()), int(b_str.strip())
    else:
        start = end = int(s)
    if start < 1 or end < start or end > total_pages:
        raise ValueError(f"Invalid page range {spec!r} for PDF with {total_pages} pages")
    return start, end


def inspect_pdf_toc(pdf_path: str | Path) -> dict[str, Any]:
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    total = len(doc)
    toc = doc.get_toc()
    entries = []
    for idx, (level, title, page) in enumerate(toc):
        end_page = total
        for next_level, _, next_page in toc[idx + 1 :]:
            if next_level <= level and next_page > page:
                end_page = next_page - 1
                break
        entries.append(
            {
                "index": idx + 1,
                "level": level,
                "title": title.strip(),
                "start_page": page,
                "end_page": end_page,
            }
        )
    doc.close()
    return {"path": str(pdf_path), "total_pages": total, "toc": entries}


def resolve_chapter_pages(pdf_path: str | Path, chapter_query: str) -> tuple[int, int, str]:
    info = inspect_pdf_toc(pdf_path)
    toc = info["toc"]
    if not toc:
        raise ValueError("PDF has no Table of Contents; please specify --pages A-B instead.")

    q = chapter_query.strip().lower()
    # Match exact chapter number like "1" -> "Chapter 1 ..." or "1 ..." at level 1
    patterns = [
        re.compile(rf"^(?:chapter|ch\.?)\s+{re.escape(q)}\b", re.IGNORECASE),
        re.compile(rf"^{re.escape(q)}(?:\s+|[:.\-—])", re.IGNORECASE),
    ]
    for pat in patterns:
        for entry in toc:
            if entry["level"] == 1 and pat.search(entry["title"]):
                return entry["start_page"], entry["end_page"], entry["title"]

    # Fallback: substring match across level 1 then any level
    for lvl_filter in ([1], None):
        for entry in toc:
            if lvl_filter is not None and entry["level"] not in lvl_filter:
                continue
            if q in entry["title"].lower():
                return entry["start_page"], entry["end_page"], entry["title"]

    raise ValueError(
        f"Chapter {chapter_query!r} not found in PDF TOC. Run `natflow-mt inspect-pdf` to view TOC."
    )


def clean_pdf_page_text(raw: str) -> str:
    """Fix common PDF extraction artifacts: hyphenated wraps, bare page numbers, trailing spaces."""
    lines = [ln.rstrip() for ln in raw.splitlines()]
    # Drop isolated page-number lines at very top/bottom
    while lines and re.fullmatch(r"\d{1,4}", lines[0].strip()):
        lines.pop(0)
    while lines and re.fullmatch(r"\d{1,4}", lines[-1].strip()):
        lines.pop()

    # Re-join words broken with hyphen across lines (e.g., "contin-\nuous" -> "continuous")
    merged: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if (
            line.endswith("-")
            and i + 1 < len(lines)
            and re.search(r"[A-Za-z]-$", line)
            and re.match(r"^[a-z]", lines[i + 1].lstrip())
        ):
            lines[i + 1] = line[:-1] + lines[i + 1].lstrip()
            i += 1
            continue
        merged.append(line)
        i += 1

    text = "\n".join(merged)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_text(
    pdf_path: str | Path,
    *,
    pages: str | None = None,
    chapter: str | None = None,
) -> tuple[str, str]:
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    total = len(doc)
    if chapter is not None and pages is not None:
        raise ValueError("Specify either --pages or --chapter, not both.")

    if chapter is not None:
        start, end, label = resolve_chapter_pages(pdf_path, chapter)
    elif pages is not None:
        start, end = parse_page_range(pages, total)
        label = f"Pages {start}-{end}"
    else:
        start, end = 1, total
        label = f"Full PDF (Pages 1-{total})"

    cleaned_pages = []
    for p in range(start - 1, end):
        cleaned_pages.append(clean_pdf_page_text(doc[p].get_text("text")))
    doc.close()
    return "\n\n".join(p for p in cleaned_pages if p), label


def _word_count(text: str) -> int:
    return len(text.split())


def semantic_chunk_text(
    text: str,
    *,
    target_words: int = 650,
    max_words: int = 900,
) -> list[TextChunk]:
    """Split text into paragraph-preserving semantic chunks without cutting mid-paragraph."""
    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        raise ValueError("Input text is empty.")

    # Split into paragraphs separated by blank lines
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
    if not raw_paras:
        raw_paras = [normalized]

    # Further split any unusually huge single paragraph by sentence boundaries
    paras: list[str] = []
    for p in raw_paras:
        if _word_count(p) <= max_words:
            paras.append(p)
        else:
            sents = re.split(r"(?<=[.!?。！？])\s+", p)
            buf: list[str] = []
            buf_w = 0
            for s in sents:
                sw = _word_count(s)
                if buf and buf_w + sw > target_words:
                    paras.append(" ".join(buf))
                    buf = [s]
                    buf_w = sw
                else:
                    buf.append(s)
                    buf_w += sw
            if buf:
                paras.append(" ".join(buf))

    heading_re = re.compile(
        r"^(?:#{1,6}\s+|(?:Chapter|Section)\s+\d+|\d+(?:\.\d+){0,3}\s+[A-Z\u4e00-\u9fff]|Problems?\b|Exercises?\b|References?\b)"
    )

    chunks: list[TextChunk] = []
    cur: list[str] = []
    cur_words = 0

    def flush(is_cont: bool = False) -> None:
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
                is_continuation=is_cont,
            )
        )
        cur = []
        cur_words = 0

    for para in paras:
        pw = _word_count(para)
        is_heading = bool(heading_re.match(para)) and pw <= 25

        # Prefer breaking right before a new section heading once chunk has reasonable mass
        if cur and is_heading and cur_words >= max(200, int(target_words * 0.55)):
            flush(is_cont=False)
            cur = [para]
            cur_words = pw
            continue

        if cur and cur_words + pw > max_words:
            flush(is_cont=False)
            cur = [para]
            cur_words = pw
            # Mark next chunk as continuation if it does not start with a heading
            if chunks and not is_heading:
                # Next flush will be continuation of previous section
                pass
            continue

        cur.append(para)
        cur_words += pw

    if cur:
        flush(is_cont=False)

    # Set continuation flag cleanly for chunks that do not open with a heading
    for i in range(1, len(chunks)):
        first_line = chunks[i].text.splitlines()[0].strip()
        if not heading_re.match(first_line):
            chunks[i].is_continuation = True

    return chunks


def load_chunks_from_input(
    input_spec: str,
    *,
    pages: str | None = None,
    chapter: str | None = None,
    chunk_words: int = 650,
) -> tuple[list[TextChunk], str]:
    """Load chunks from stdin ('-'), JSON manifest, PDF, or TXT/MD file."""
    if input_spec == "-":
        raw = sys.stdin.read()
        chunks = semantic_chunk_text(raw, target_words=chunk_words, max_words=int(chunk_words * 1.4))
        return chunks, "stdin"

    path = Path(input_spec).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "chunks" in data:
            items = data["chunks"]
        elif isinstance(data, list):
            items = data
        else:
            raise ValueError("JSON input must be a list of chunk objects or {'chunks': [...]}.")
        chunks = []
        for idx, item in enumerate(items, 1):
            if not isinstance(item, dict) or "text" not in item:
                raise ValueError(f"Chunk #{idx} missing required 'text' field.")
            chunks.append(
                TextChunk(
                    id=str(item.get("id") or f"chunk{idx}"),
                    title=str(item.get("title") or f"Chunk {idx}"),
                    text=str(item["text"]).strip(),
                    is_continuation=bool(item.get("is_continuation", False)),
                )
            )
        return chunks, path.name

    if suffix == ".pdf":
        raw, label = extract_pdf_text(path, pages=pages, chapter=chapter)
        chunks = semantic_chunk_text(raw, target_words=chunk_words, max_words=int(chunk_words * 1.4))
        return chunks, f"{path.name} ({label})"

    raw = path.read_text(encoding="utf-8")
    chunks = semantic_chunk_text(raw, target_words=chunk_words, max_words=int(chunk_words * 1.4))
    return chunks, path.name
