"""Command-line interface for natflow-mt (Markdown-only input, agent-friendly)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .ingest import load_markdown_input
from .llm_client import OpenAICompatClient
from .pipeline import PipelineOptions, TranslationPipeline


def _cmd_check_env(args: argparse.Namespace) -> int:
    cfg = load_config(
        args.env_file,
        override_model=args.model,
        override_reasoning=args.reasoning_effort,
    )
    info = {
        "env_file": str(cfg.env_path) if cfg.env_path else None,
        "primary": {
            "base_url": cfg.primary.base_url,
            "model": cfg.primary.model,
            "reasoning_effort": cfg.primary.reasoning_effort,
            "max_tokens": cfg.primary.max_tokens,
            "timeout_sec": cfg.primary.timeout_sec,
        },
        "audit": {
            "base_url": cfg.audit.base_url,
            "model": cfg.audit.model,
            "reasoning_effort": cfg.audit.reasoning_effort,
        },
    }
    if not args.no_ping:
        client = OpenAICompatClient(cfg.primary)
        models = client.list_models(timeout_sec=10)
        info["reachable"] = True
        info["model_listed"] = cfg.primary.model in models
        info["available_models_count"] = len(models)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def _cmd_translate(args: argparse.Namespace) -> int:
    cfg = load_config(
        args.env_file,
        override_model=args.model,
        override_reasoning=args.reasoning_effort,
    )
    chunks, source_label = load_markdown_input(
        args.input,
        chunk_words=args.chunk_words,
    )

    out_path = Path(args.output).expanduser().resolve()
    work_dir = (
        Path(args.work_dir).expanduser().resolve()
        if args.work_dir
        else out_path.parent / f".{out_path.stem}.work"
    )

    primary_client = OpenAICompatClient(cfg.primary)
    audit_client = (
        OpenAICompatClient(cfg.audit)
        if cfg.audit != cfg.primary
        else primary_client
    )

    # Auto-infer output format from extension if --format is not explicitly set
    fmt = args.format
    if fmt is None:
        fmt = "txt" if out_path.suffix.lower() == ".txt" else "md"

    opts = PipelineOptions(
        style=args.style,
        style_file=Path(args.style_file).expanduser().resolve() if args.style_file else None,
        glossary_file=Path(args.glossary_file).expanduser().resolve() if args.glossary_file else None,
        save_glossary=Path(args.save_glossary).expanduser().resolve() if args.save_glossary else None,
        skip_step0=args.skip_step0,
        plain_text=(fmt == "txt"),
        concurrency=max(1, args.concurrency),
        resume=not args.no_resume,
        verbose=not args.quiet,
    )

    if not args.quiet:
        print(
            f"[natflow-mt] source={source_label} | chunks={len(chunks)} | out_format={fmt} "
            f"| model={cfg.primary.model} | reasoning={cfg.primary.reasoning_effort} "
            f"| max_tokens={cfg.primary.max_tokens}",
            flush=True,
        )

    pipeline = TranslationPipeline(primary_client, audit_client, options=opts)
    report = pipeline.run(
        chunks,
        output_path=out_path,
        work_dir=work_dir,
        source_label=source_label,
    )

    if args.json_summary:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif not args.quiet:
        print(
            f"[natflow-mt] DONE -> {report['output_path']} "
            f"({report['output_chars']} chars, {report['audit_issues_caught']} gate issues patched, "
            f"{report['elapsed_sec']}s)",
            flush=True,
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="natflow-mt",
        description=(
            "Source-isolated anti-translationese LLM translation pipeline for Markdown "
            "(Literal -> Feature-Guided Native Polish -> Bilingual Minimal-Patch Gate)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # check-env
    p_env = sub.add_parser("check-env", help="Verify .env configuration and endpoint connectivity.")
    p_env.add_argument("--env-file", default=None, help="Path to .env file.")
    p_env.add_argument("--model", default=None, help="Override LLM_MODEL.")
    p_env.add_argument("--reasoning-effort", default=None, help="Override LLM_REASONING_EFFORT.")
    p_env.add_argument("--no-ping", action="store_true", help="Skip /models HTTP connectivity check.")
    p_env.set_defaults(func=_cmd_check_env)

    # translate
    p_tr = sub.add_parser("translate", help="Translate a Markdown file (or stdin) via Optimized Scheme B.")
    p_tr.add_argument(
        "-i", "--input", required=True,
        help="Input Markdown file (.md / .markdown) or '-' for stdin. Parse PDF/DOCX to Markdown upstream (e.g. via MinerU).",
    )
    p_tr.add_argument("-o", "--output", required=True, help="Output file path (.md or .txt).")
    p_tr.add_argument(
        "--format", choices=["md", "txt"], default=None,
        help="Output format (default: inferred from output extension; .txt -> plain text, otherwise md).",
    )
    p_tr.add_argument("--chunk-words", type=int, default=650, help="Target words per semantic chunk (default: 650).")
    p_tr.add_argument(
        "--style", choices=["textbook", "tech", "article"], default="textbook",
        help="Built-in native Chinese style exemplar preset (default: textbook).",
    )
    p_tr.add_argument("--style-file", default=None, help="Path to custom native Chinese style exemplar text.")
    p_tr.add_argument("--glossary-file", default=None, help="Reuse a pre-locked glossary/tone file (skips Step 0).")
    p_tr.add_argument("--save-glossary", default=None, help="Save Step 0 glossary to file for multi-chapter reuse.")
    p_tr.add_argument("--skip-step0", action="store_true", help="Skip Step 0 global glossary extraction.")
    p_tr.add_argument("--work-dir", default=None, help="Directory for checkpoint.json and report.json.")
    p_tr.add_argument("--concurrency", type=int, default=1, help="Parallel chunk workers (default: 1 for tail flow).")
    p_tr.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint and start fresh.")
    p_tr.add_argument("--env-file", default=None, help="Explicit .env file path.")
    p_tr.add_argument("--model", default=None, help="Override LLM_MODEL from .env.")
    p_tr.add_argument("--reasoning-effort", default=None, help="Override LLM_REASONING_EFFORT from .env.")
    p_tr.add_argument("--json-summary", action="store_true", help="Print JSON summary report to stdout.")
    p_tr.add_argument("-q", "--quiet", action="store_true", help="Suppress per-step progress logs.")
    p_tr.set_defaults(func=_cmd_translate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        print(f"[natflow-mt] ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
