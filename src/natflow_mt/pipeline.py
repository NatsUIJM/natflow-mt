"""Resumable Optimized Scheme B Pipeline: Step 0 -> Literal -> Source-Isolated Polish -> Gate -> Patch."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .ingest import TextChunk
from .llm_client import OpenAICompatClient, sanitize_output, strip_think_blocks
from .prompts import (
    build_step0_prompt,
    build_step1_literal_prompt,
    build_step2_polish_prompt,
    build_step3_gate_prompt,
    build_step4_patch_prompt,
    get_style_exemplars,
)


@dataclass
class PipelineOptions:
    style: str = "textbook"
    style_file: Path | None = None
    glossary_file: Path | None = None
    save_glossary: Path | None = None
    skip_step0: bool = False
    plain_text: bool = True
    concurrency: int = 1
    resume: bool = True
    verbose: bool = True
    temp_literal: float = 0.1
    temp_polish: float = 0.5
    temp_gate: float = 0.1
    temp_patch: float = 0.2


def parse_audit_json(raw: str) -> list[dict[str, Any]]:
    cleaned = strip_think_blocks(raw)
    m = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    if not m:
        return []
    try:
        parsed = json.loads(m.group(0))
        return [x for x in parsed if isinstance(x, dict)] if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def _min_expected_chars(source_text: str) -> int:
    # Conservative lower bound so short problem sets pass while truncated chunks fail
    words = len(source_text.split())
    return max(20, min(250, int(words * 0.5)))


def _strip_chapter_outline_if_any(glossary_text: str) -> str:
    """Guardrail: strip any accidental '三、...' outline section so chunks never leak other sections."""
    for marker in ("三、篇章", "三、章节", "三、结构", "3. 篇章", "3. 章节"):
        if marker in glossary_text:
            return glossary_text.split(marker, 1)[0].strip()
    return glossary_text.strip()


class TranslationPipeline:
    def __init__(
        self,
        primary_client: OpenAICompatClient,
        audit_client: OpenAICompatClient | None = None,
        *,
        options: PipelineOptions | None = None,
    ) -> None:
        self.primary = primary_client
        self.audit = audit_client or primary_client
        self.opts = options or PipelineOptions()
        self._lock = threading.Lock()

    def _load_ckpt(self, ckpt_path: Path) -> dict[str, Any]:
        if self.opts.resume and ckpt_path.exists():
            return json.loads(ckpt_path.read_text(encoding="utf-8"))
        return {"glossary": None, "chunks": {}, "stats": []}

    def _save_ckpt(self, ckpt_path: Path, ckpt: dict[str, Any]) -> None:
        with self._lock:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = ckpt_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(ckpt, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, ckpt_path)

    def _resolve_glossary(self, chunks: list[TextChunk], ckpt: dict[str, Any], ckpt_path: Path) -> str:
        if self.opts.glossary_file is not None:
            text = _strip_chapter_outline_if_any(
                self.opts.glossary_file.read_text(encoding="utf-8")
            )
            ckpt["glossary"] = text
            self._save_ckpt(ckpt_path, ckpt)
            return text

        if self.opts.skip_step0:
            text = f"一、目标读者与行文基调\n面向中文专业读者（预设：{self.opts.style}），准确、克制、流畅。\n\n二、核心术语中英对照锁定表\n（未预设，按学科通用标准译名保持一致）"
            ckpt["glossary"] = text
            self._save_ckpt(ckpt_path, ckpt)
            return text

        if ckpt.get("glossary"):
            if self.opts.verbose:
                print("[Step0] loaded glossary from checkpoint", flush=True)
            return str(ckpt["glossary"])

        # Cap Step 0 sample to ~4000 words so huge documents still produce crisp terminology lists
        sample_parts: list[str] = []
        word_budget = 4000
        used = 0
        for ch in chunks:
            w = len(ch.text.split())
            if used + w > word_budget and sample_parts:
                break
            sample_parts.append(ch.text)
            used += w
        sample_text = "\n\n".join(sample_parts)

        prompt = build_step0_prompt(sample_text, style_name=self.opts.style)
        res = self.primary.chat(
            [{"role": "user", "content": prompt}],
            temperature=0.1,
            label="Step0_Glossary",
            min_chars=40,
            verbose=self.opts.verbose,
        )
        glossary = _strip_chapter_outline_if_any(sanitize_output(res.content, plain_text=True))
        ckpt["glossary"] = glossary
        ckpt["stats"].append(
            {
                "label": res.label,
                "model": res.model,
                "sec": res.elapsed_sec,
                "chars": len(glossary),
                "usage": res.usage,
            }
        )
        self._save_ckpt(ckpt_path, ckpt)

        if self.opts.save_glossary is not None:
            self.opts.save_glossary.parent.mkdir(parents=True, exist_ok=True)
            self.opts.save_glossary.write_text(glossary + "\n", encoding="utf-8")

        return glossary

    def _process_chunk(
        self,
        chunk: TextChunk,
        glossary: str,
        style_exemplars: str,
        ckpt: dict[str, Any],
        ckpt_path: Path,
        *,
        prev_tail: str = "",
    ) -> dict[str, Any]:
        cid = chunk.id
        with self._lock:
            rec: dict[str, Any] = dict(ckpt["chunks"].get(cid, {}))
        min_c = _min_expected_chars(chunk.text)

        def commit(stat_item: dict[str, Any] | None = None) -> None:
            with self._lock:
                ckpt["chunks"][cid] = dict(rec)
                if stat_item is not None:
                    ckpt["stats"].append(stat_item)
            self._save_ckpt(ckpt_path, ckpt)

        # Step 1: High-fidelity literal translation
        if "literal" not in rec:
            p1 = build_step1_literal_prompt(
                chunk.text,
                glossary,
                prev_tail=prev_tail,
                is_continuation=chunk.is_continuation,
                plain_text=self.opts.plain_text,
            )
            r1 = self.primary.chat(
                [{"role": "user", "content": p1}],
                temperature=self.opts.temp_literal,
                label=f"{cid}_S1_Literal",
                min_chars=min_c,
                verbose=self.opts.verbose,
            )
            rec["literal"] = sanitize_output(r1.content, plain_text=self.opts.plain_text)
            commit(
                {
                    "label": r1.label,
                    "model": r1.model,
                    "sec": r1.elapsed_sec,
                    "chars": len(rec["literal"]),
                    "usage": r1.usage,
                }
            )

        # Step 2: Source-isolated feature-guided native polish (NO English source!)
        if "polished" not in rec:
            p2 = build_step2_polish_prompt(
                rec["literal"],
                glossary,
                style_exemplars,
                plain_text=self.opts.plain_text,
            )
            r2 = self.primary.chat(
                [{"role": "user", "content": p2}],
                temperature=self.opts.temp_polish,
                label=f"{cid}_S2_Polish",
                min_chars=min_c,
                verbose=self.opts.verbose,
            )
            rec["polished"] = sanitize_output(r2.content, plain_text=self.opts.plain_text)
            commit(
                {
                    "label": r2.label,
                    "model": r2.model,
                    "sec": r2.elapsed_sec,
                    "chars": len(rec["polished"]),
                    "usage": r2.usage,
                }
            )

        # Step 3: Bilingual minimal-patch verification gate
        if "audit" not in rec:
            p3 = build_step3_gate_prompt(
                chunk.text,
                rec["literal"],
                rec["polished"],
                glossary,
            )
            r3 = self.audit.chat(
                [{"role": "user", "content": p3}],
                temperature=self.opts.temp_gate,
                label=f"{cid}_S3_Gate",
                min_chars=2,
                verbose=self.opts.verbose,
            )
            issues = parse_audit_json(r3.content)
            rec["audit_raw"] = strip_think_blocks(r3.content)
            rec["audit"] = issues
            commit(
                {
                    "label": r3.label,
                    "model": r3.model,
                    "sec": r3.elapsed_sec,
                    "issues": len(issues),
                    "usage": r3.usage,
                }
            )

        # Step 4: Conditional surgical patch (only when gate flags hard issues)
        if "final" not in rec:
            issues = rec.get("audit") or []
            if issues:
                issues_str = json.dumps(issues, ensure_ascii=False, indent=2)
                p4 = build_step4_patch_prompt(
                    rec["polished"],
                    issues_str,
                    plain_text=self.opts.plain_text,
                )
                r4 = self.primary.chat(
                    [{"role": "user", "content": p4}],
                    temperature=self.opts.temp_patch,
                    label=f"{cid}_S4_Patch",
                    min_chars=min_c,
                    verbose=self.opts.verbose,
                )
                rec["final"] = sanitize_output(r4.content, plain_text=self.opts.plain_text)
                commit(
                    {
                        "label": r4.label,
                        "model": r4.model,
                        "sec": r4.elapsed_sec,
                        "chars": len(rec["final"]),
                        "usage": r4.usage,
                    }
                )
            else:
                rec["final"] = rec["polished"]
                commit(None)

        return rec

    def run(
        self,
        chunks: list[TextChunk],
        *,
        output_path: Path,
        work_dir: Path,
        source_label: str = "",
    ) -> dict[str, Any]:
        t_start = time.time()
        work_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = work_dir / "checkpoint.json"
        ckpt = self._load_ckpt(ckpt_path)

        custom_style = (
            self.opts.style_file.read_text(encoding="utf-8") if self.opts.style_file else None
        )
        style_exemplars = get_style_exemplars(self.opts.style, custom_style)
        glossary = self._resolve_glossary(chunks, ckpt, ckpt_path)

        if self.opts.concurrency <= 1:
            prev_tail = ""
            for ch in chunks:
                rec = self._process_chunk(
                    ch,
                    glossary,
                    style_exemplars,
                    ckpt,
                    ckpt_path,
                    prev_tail=prev_tail,
                )
                prev_tail = rec["final"][-140:]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.opts.concurrency) as ex:
                futs = [
                    ex.submit(
                        self._process_chunk,
                        ch,
                        glossary,
                        style_exemplars,
                        ckpt,
                        ckpt_path,
                    )
                    for ch in chunks
                ]
                for fu in futs:
                    fu.result()

        assembled_parts = [ckpt["chunks"][ch.id]["final"].strip() for ch in chunks]
        final_text = "\n\n".join(assembled_parts).strip() + "\n"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(final_text, encoding="utf-8")

        total_issues = sum(len(ckpt["chunks"][ch.id].get("audit") or []) for ch in chunks)
        patched_chunks = sum(1 for ch in chunks if ckpt["chunks"][ch.id].get("audit"))
        total_in = sum((s.get("usage") or {}).get("prompt_tokens", 0) for s in ckpt["stats"])
        total_out = sum((s.get("usage") or {}).get("completion_tokens", 0) for s in ckpt["stats"])

        report = {
            "source": source_label,
            "output_path": str(output_path),
            "work_dir": str(work_dir),
            "primary_model": self.primary.endpoint.model,
            "audit_model": self.audit.endpoint.model,
            "reasoning_effort": self.primary.endpoint.reasoning_effort,
            "chunks_count": len(chunks),
            "source_words": sum(len(c.text.split()) for c in chunks),
            "output_chars": len(final_text),
            "audit_issues_caught": total_issues,
            "chunks_patched": patched_chunks,
            "llm_calls": len(ckpt["stats"]),
            "total_prompt_tokens": total_in,
            "total_completion_tokens": total_out,
            "elapsed_sec": round(time.time() - t_start, 2),
        }
        (work_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return report
