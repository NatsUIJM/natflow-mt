"""Minimal OpenAI-compatible HTTP client with retries and truncation guards."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .config import LLMEndpointConfig


@dataclass
class LLMCallResult:
    content: str
    elapsed_sec: float
    finish_reason: str
    usage: dict[str, Any]
    model: str
    label: str


def strip_think_blocks(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def sanitize_output(text: str, *, plain_text: bool = True) -> str:
    text = strip_think_blocks(text)
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    if plain_text:
        text = re.sub(r"(?m)^#{1,6}\s+", "", text)
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    return text.strip()


class OpenAICompatClient:
    """Zero-dependency OpenAI-compatible chat completions client."""

    def __init__(self, endpoint: LLMEndpointConfig, *, max_retries: int = 4) -> None:
        self.endpoint = endpoint
        self.max_retries = max_retries

    def list_models(self, timeout_sec: int = 10) -> list[str]:
        req = urllib.request.Request(
            self.endpoint.models_url,
            headers={"Authorization": f"Bearer {self.endpoint.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return [m.get("id", "") for m in body.get("data", []) if isinstance(m, dict)]

    def build_payload(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.endpoint.model,
            "messages": messages,
            "temperature": temperature,
        }
        if self.endpoint.reasoning_effort is not None:
            payload["reasoning_effort"] = self.endpoint.reasoning_effort
        if self.endpoint.max_tokens is not None:
            payload["max_tokens"] = self.endpoint.max_tokens
        return payload

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        label: str = "",
        min_chars: int = 1,
        verbose: bool = True,
    ) -> LLMCallResult:
        payload = self.build_payload(messages, temperature=temperature)
        data = json.dumps(payload).encode("utf-8")
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            t0 = time.time()
            try:
                req = urllib.request.Request(
                    self.endpoint.chat_completions_url,
                    data=data,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.endpoint.api_key}",
                    },
                )
                with urllib.request.urlopen(req, timeout=self.endpoint.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))

                choices = body.get("choices") or []
                if not choices:
                    raise ValueError(f"Empty choices in API response: {body}")

                ch0 = choices[0]
                finish_reason = str(ch0.get("finish_reason") or "")
                raw_content = ch0.get("message", {}).get("content") or ""
                clean = strip_think_blocks(raw_content)
                elapsed = round(time.time() - t0, 2)
                usage = body.get("usage") or {}

                if finish_reason != "stop":
                    raise ValueError(
                        f"Non-stop finish_reason={finish_reason!r} (chars={len(clean)}). "
                        "If using high reasoning effort, leave LLM_MAX_TOKENS empty."
                    )
                if len(clean) < min_chars:
                    raise ValueError(
                        f"Output too short: {len(clean)} chars < min_chars={min_chars}"
                    )

                if verbose:
                    print(
                        f"[{label}] ok in {elapsed}s | finish={finish_reason} "
                        f"| chars={len(clean)} | in={usage.get('prompt_tokens')} "
                        f"out={usage.get('completion_tokens')}",
                        flush=True,
                    )

                return LLMCallResult(
                    content=raw_content,
                    elapsed_sec=elapsed,
                    finish_reason=finish_reason,
                    usage=usage,
                    model=self.endpoint.model,
                    label=label,
                )
            except Exception as exc:
                last_err = exc
                wait = min(20, 2 * attempt)
                if verbose:
                    print(
                        f"[{label}] attempt {attempt}/{self.max_retries} failed: {exc}; "
                        f"retry in {wait}s",
                        flush=True,
                    )
                if attempt < self.max_retries:
                    time.sleep(wait)

        raise RuntimeError(f"[{label}] failed after {self.max_retries} attempts: {last_err}")
