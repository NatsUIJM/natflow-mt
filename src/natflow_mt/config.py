"""Configuration loader reading LLM settings from .env and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class LLMEndpointConfig:
    base_url: str
    api_key: str
    model: str
    reasoning_effort: str | None = None
    max_tokens: int | None = None
    timeout_sec: int = 300

    @property
    def chat_completions_url(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    @property
    def models_url(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            base = base[: -len("/chat/completions")]
        return f"{base}/models"


@dataclass(frozen=True)
class AppConfig:
    primary: LLMEndpointConfig
    audit: LLMEndpointConfig
    env_path: Path | None = None


def _clean_opt(val: str | None) -> str | None:
    if val is None:
        return None
    s = val.strip()
    return s if s else None


def _parse_int_opt(val: str | None, name: str) -> int | None:
    s = _clean_opt(val)
    if s is None:
        return None
    try:
        parsed = int(s)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {s!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be positive, got {parsed}")
    return parsed


def _normalize_reasoning(val: str | None) -> str | None:
    s = _clean_opt(val)
    if s is None or s.lower() in {"none", "off", "false", "0", "disabled"}:
        return None
    return s.lower()


def discover_env_file(explicit: str | Path | None = None) -> Path | None:
    if explicit is not None:
        p = Path(explicit).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Specified env file not found: {p}")
        return p

    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def load_config(
    env_file: str | Path | None = None,
    *,
    override_model: str | None = None,
    override_reasoning: str | None = None,
) -> AppConfig:
    env_path = discover_env_file(env_file)
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=False)

    base_url = _clean_opt(os.getenv("LLM_BASE_URL"))
    api_key = _clean_opt(os.getenv("LLM_API_KEY"))
    model = _clean_opt(override_model) or _clean_opt(os.getenv("LLM_MODEL"))
    reasoning = _normalize_reasoning(
        override_reasoning if override_reasoning is not None else os.getenv("LLM_REASONING_EFFORT")
    )
    max_tokens = _parse_int_opt(os.getenv("LLM_MAX_TOKENS"), "LLM_MAX_TOKENS")
    timeout_sec = _parse_int_opt(os.getenv("LLM_TIMEOUT_SEC"), "LLM_TIMEOUT_SEC") or 300

    missing = []
    if not base_url:
        missing.append("LLM_BASE_URL")
    if not api_key:
        missing.append("LLM_API_KEY")
    if not model:
        missing.append("LLM_MODEL")
    if missing:
        hint = f" (checked {env_path})" if env_path else " (no .env file found)"
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}{hint}")

    primary = LLMEndpointConfig(
        base_url=base_url,
        api_key=api_key,
        model=model,
        reasoning_effort=reasoning,
        max_tokens=max_tokens,
        timeout_sec=timeout_sec,
    )

    audit_base = _clean_opt(os.getenv("AUDIT_LLM_BASE_URL")) or primary.base_url
    audit_key = _clean_opt(os.getenv("AUDIT_LLM_API_KEY")) or primary.api_key
    audit_model = _clean_opt(os.getenv("AUDIT_LLM_MODEL")) or primary.model
    raw_audit_reason = os.getenv("AUDIT_LLM_REASONING_EFFORT")
    audit_reason = (
        _normalize_reasoning(raw_audit_reason)
        if _clean_opt(raw_audit_reason) is not None
        else primary.reasoning_effort
    )

    audit = LLMEndpointConfig(
        base_url=audit_base,
        api_key=audit_key,
        model=audit_model,
        reasoning_effort=audit_reason,
        max_tokens=primary.max_tokens,
        timeout_sec=primary.timeout_sec,
    )

    return AppConfig(primary=primary, audit=audit, env_path=env_path)
