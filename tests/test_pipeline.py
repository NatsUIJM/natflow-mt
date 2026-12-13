"""Unit tests for natflow-mt (Markdown-only ingest, structure-safe chunker, config, and mock pipeline)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from natflow_mt.config import LLMEndpointConfig, load_config
from natflow_mt.ingest import load_markdown_input, semantic_chunk_markdown, split_markdown_blocks
from natflow_mt.llm_client import LLMCallResult, OpenAICompatClient, sanitize_output
from natflow_mt.pipeline import PipelineOptions, TranslationPipeline, parse_audit_json


def test_config_loads_env_and_omits_empty_max_tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in [
        "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "LLM_REASONING_EFFORT",
        "LLM_MAX_TOKENS", "LLM_TIMEOUT_SEC",
        "AUDIT_LLM_BASE_URL", "AUDIT_LLM_API_KEY", "AUDIT_LLM_MODEL", "AUDIT_LLM_REASONING_EFFORT",
    ]:
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_BASE_URL=http://127.0.0.1:8788/v1\n"
        "LLM_API_KEY=test-key\n"
        "LLM_MODEL=deepseek-v4.1-flash\n"
        "LLM_REASONING_EFFORT=high\n"
        "LLM_MAX_TOKENS=\n"
        "LLM_TIMEOUT_SEC=240\n",
        encoding="utf-8",
    )
    cfg = load_config(env_file)
    assert cfg.primary.base_url == "http://127.0.0.1:8788/v1"
    assert cfg.primary.model == "deepseek-v4.1-flash"
    assert cfg.primary.reasoning_effort == "high"
    assert cfg.primary.max_tokens is None
    assert cfg.primary.timeout_sec == 240
    assert cfg.audit == cfg.primary

    client = OpenAICompatClient(cfg.primary)
    payload = client.build_payload([{"role": "user", "content": "hi"}], temperature=0.3)
    assert payload["reasoning_effort"] == "high"
    assert "max_tokens" not in payload


def test_rejects_non_markdown_files(tmp_path: Path) -> None:
    pdf_fake = tmp_path / "book.pdf"
    pdf_fake.write_bytes(b"%PDF-1.4")
    with pytest.raises(ValueError, match="only accepts Markdown"):
        load_markdown_input(str(pdf_fake))

    txt_fake = tmp_path / "notes.txt"
    txt_fake.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="only accepts Markdown"):
        load_markdown_input(str(txt_fake))


def test_markdown_block_splitter_protects_math_code_and_tables() -> None:
    md = (
        "# Section 1\n\n"
        "Intro paragraph.\n\n"
        "$$\nP = V \\cdot I\n\nQ = V \\cdot I \\sin\\phi\n$$\n\n"
        "```python\ndef f():\n\n    return 1\n```\n\n"
        "| A | B |\n|---|---|\n| 1 | 2 |\n"
    )
    blocks = split_markdown_blocks(md)
    assert blocks[0] == "# Section 1"
    assert any(b.startswith("$$") and b.endswith("$$") and "Q = V" in b for b in blocks)
    assert any(b.startswith("```python") and b.endswith("```") for b in blocks)
    assert any(b.startswith("| A | B |") and "| 1 | 2 |" in b for b in blocks)


def test_semantic_chunk_markdown_splits_on_headings_without_dangling() -> None:
    sec1 = "# 1.1 Overview\n\n" + ("Power systems deliver energy reliably. " * 60)
    sec2 = "## 1.2 Architecture\n\n" + ("Transformers step voltages up and down. " * 60)
    chunks = semantic_chunk_markdown(sec1 + "\n\n" + sec2, target_words=280, max_words=400)
    assert len(chunks) == 2
    assert chunks[0].text.startswith("# 1.1 Overview")
    assert chunks[1].text.startswith("## 1.2 Architecture")
    assert not chunks[1].is_continuation


def test_sanitize_and_audit_parser() -> None:
    raw = "<think>internal thought</think>\n```markdown\n## 1.1 标题\n这是**加粗**文本。\n```"
    assert sanitize_output(raw, plain_text=False) == "## 1.1 标题\n这是**加粗**文本。"
    assert sanitize_output(raw, plain_text=True) == "1.1 标题\n这是加粗文本。"
    audit = parse_audit_json('<think>checking</think>[{"type": "漏译", "minimal_patch": "补回约5%"}]')
    assert len(audit) == 1 and audit[0]["type"] == "漏译"
    assert parse_audit_json("[]") == []


class FakeClient(OpenAICompatClient):
    """Mock client verifying Step 2 source-isolation and Step 3 gate patch."""

    def __init__(self) -> None:
        super().__init__(
            LLMEndpointConfig(
                base_url="http://mock/v1", api_key="k", model="mock-flash", reasoning_effort="high"
            )
        )
        self.calls: list[dict] = []

    def chat(self, messages, *, temperature=0.2, label="", min_chars=1, verbose=True) -> LLMCallResult:
        prompt = messages[0]["content"]
        self.calls.append({"label": label, "prompt": prompt, "temperature": temperature})

        if label == "Step0_Glossary":
            content = (
                "一、目标读者与行文基调\n面向电气工程专业读者。\n\n"
                "二、核心术语中英对照锁定表\ntransmission line—输电线路；substation—变电站。\n\n"
                "三、篇章结构脉络\n这段大纲应被自动剥离，绝不泄露给分块！"
            )
        elif label.endswith("_S1_Literal"):
            content = "# 1.1 输电\n\n输电线路被用于在远距离上对大量电能进行输送，其电压通常被限制在低于30千伏。\n\n$$P = V I$$"
        elif label.endswith("_S2_Polish"):
            assert "Transmission lines are designed" not in prompt
            assert "这段大纲应被自动剥离" not in prompt
            content = "# 1.1 输电\n\n输电线路用于远距离输送大量电能，电压通常限制在30千伏以下。\n\n$$P = V I$$"
        elif label.endswith("_S3_Gate"):
            content = json.dumps(
                [
                    {
                        "type": "语义偏移",
                        "source_basis": "less than 30 kV",
                        "current_zh": "30千伏以下",
                        "minimal_patch": "改为“低于30千伏”",
                    }
                ],
                ensure_ascii=False,
            )
        elif label.endswith("_S4_Patch"):
            content = "# 1.1 输电\n\n输电线路用于远距离输送大量电能，电压通常限制在低于30千伏。\n\n$$P = V I$$"
        else:
            raise AssertionError(f"Unexpected label: {label}")

        return LLMCallResult(
            content=content,
            elapsed_sec=0.01,
            finish_reason="stop",
            usage={"prompt_tokens": 100, "completion_tokens": 50},
            model="mock-flash",
            label=label,
        )


def test_end_to_end_markdown_pipeline_and_resume(tmp_path: Path) -> None:
    inp = tmp_path / "sample.md"
    inp.write_text(
        "# 1.1 Transmission\n\nTransmission lines are designed to carry large power over long distances, "
        "while generator output voltages are typically limited to less than 30 kV.\n\n$$P = V I$$\n",
        encoding="utf-8",
    )
    chunks, label = load_markdown_input(str(inp))
    assert len(chunks) == 1

    out_file = tmp_path / "out.md"
    work_dir = tmp_path / "work"
    fake = FakeClient()

    pipe = TranslationPipeline(fake, options=PipelineOptions(plain_text=False, verbose=False, resume=True))
    report = pipe.run(chunks, output_path=out_file, work_dir=work_dir, source_label=label)

    out_text = out_file.read_text(encoding="utf-8")
    assert "低于30千伏" in out_text
    assert "$$P = V I$$" in out_text
    assert report["audit_issues_caught"] == 1
    assert report["chunks_patched"] == 1
    assert len(fake.calls) == 5

    # Resuming should make 0 additional LLM calls
    report2 = pipe.run(chunks, output_path=out_file, work_dir=work_dir, source_label=label)
    assert len(fake.calls) == 5
    assert report2["output_chars"] == report["output_chars"]
