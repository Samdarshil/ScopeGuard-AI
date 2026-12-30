"""Runtime settings, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / ".cache" / "scopeguard"

SUPPORTED_PROVIDERS = ("anthropic", "openai_compatible")
SUPPORTED_BACKENDS = ("auto", "onnx", "tfidf")


class ConfigError(ValueError):
    """A setting is present but unusable."""


def _number(env: Mapping[str, str], name: str, default: float, low: float, high: float) -> float:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc
    if not low <= value <= high:
        raise ConfigError(f"{name} must be between {low} and {high}, got {value}")
    return value


@dataclass(frozen=True)
class Settings:
    llm_provider: str = ""
    llm_model: str = ""
    llm_api_key: str = field(default="", repr=False)  # never appears in logs or reprs
    llm_base_url: str = ""
    llm_timeout: float = 30.0
    confidence_threshold: float = 0.55
    top_k: int = 5
    embedding_backend: str = "auto"
    model_dir: str = ""
    max_request_chars: int = 2000
    max_blueprint_kb: int = 200

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_provider)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        if env is None:
            try:
                from dotenv import load_dotenv

                load_dotenv(PROJECT_ROOT / ".env", override=False)
            except ImportError:  # pragma: no cover - python-dotenv is a listed dependency
                pass
            env = os.environ

        provider = (env.get("LLM_PROVIDER") or "").strip().lower()
        if provider in ("none", "off"):
            provider = ""
        if provider and provider not in SUPPORTED_PROVIDERS:
            raise ConfigError(f"LLM_PROVIDER must be one of {SUPPORTED_PROVIDERS} or empty, got {provider!r}")

        backend = (env.get("SCOPEGUARD_EMBEDDING_BACKEND") or "auto").strip().lower()
        if backend not in SUPPORTED_BACKENDS:
            raise ConfigError(f"SCOPEGUARD_EMBEDDING_BACKEND must be one of {SUPPORTED_BACKENDS}, got {backend!r}")

        return cls(
            llm_provider=provider,
            llm_model=(env.get("LLM_MODEL") or "").strip(),
            llm_api_key=(env.get("LLM_API_KEY") or "").strip(),
            llm_base_url=(env.get("LLM_BASE_URL") or "").strip().rstrip("/"),
            llm_timeout=_number(env, "LLM_TIMEOUT_SECONDS", 30.0, 1.0, 300.0),
            confidence_threshold=_number(env, "SCOPEGUARD_CONFIDENCE_THRESHOLD", 0.55, 0.0, 1.0),
            top_k=int(_number(env, "SCOPEGUARD_TOP_K", 5, 1, 20)),
            embedding_backend=backend,
            model_dir=(env.get("SCOPEGUARD_MODEL_DIR") or "").strip(),
            max_request_chars=int(_number(env, "SCOPEGUARD_MAX_REQUEST_CHARS", 2000, 100, 20000)),
            max_blueprint_kb=int(_number(env, "SCOPEGUARD_MAX_BLUEPRINT_KB", 200, 1, 1000)),
        )
