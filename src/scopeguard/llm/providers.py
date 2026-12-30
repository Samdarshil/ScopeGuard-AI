"""Minimal HTTP clients for the external language model."""

from __future__ import annotations

from typing import Protocol
from urllib.parse import urlsplit

import requests

from scopeguard.config import Settings

MAX_OUTPUT_TOKENS = 2000


class LLMError(RuntimeError):
    """The model could not be used. Messages never contain keys or request content."""


class LLMProvider(Protocol):
    name: str
    model: str

    def complete(self, system: str, user: str) -> str: ...


def _post(url: str, headers: dict[str, str], body: dict, timeout: float) -> dict:
    try:
        response = requests.post(url, headers=headers, json=body, timeout=timeout, allow_redirects=False)
    except requests.RequestException as exc:
        raise LLMError(f"Request to the model provider failed ({type(exc).__name__}).") from exc
    if response.status_code != 200:
        raise LLMError(f"The model provider returned HTTP {response.status_code}.")
    try:
        return response.json()
    except ValueError as exc:
        raise LLMError("The model provider returned a response that is not JSON.") from exc


class AnthropicProvider:
    name = "anthropic"
    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, api_key: str, model: str, timeout: float = 30.0) -> None:
        self._api_key = api_key
        self.model = model
        self.timeout = timeout

    def complete(self, system: str, user: str) -> str:
        payload = _post(
            self.URL,
            {"x-api-key": self._api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            {
                "model": self.model,
                "max_tokens": MAX_OUTPUT_TOKENS,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
            self.timeout,
        )
        try:
            text = "".join(block["text"] for block in payload["content"] if block.get("type") == "text")
        except (KeyError, TypeError, AttributeError) as exc:
            raise LLMError("Unexpected response shape from the model provider.") from exc
        if not text:
            raise LLMError("The model returned no text.")
        return text


class OpenAICompatibleProvider:
    """Any server with a /chat/completions endpoint, including local ones."""

    name = "openai_compatible"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model = model
        self.timeout = timeout

    def complete(self, system: str, user: str) -> str:
        headers = {"content-type": "application/json"}
        if self._api_key:
            headers["authorization"] = f"Bearer {self._api_key}"
        payload = _post(
            f"{self.base_url}/chat/completions",
            headers,
            {
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
            self.timeout,
        )
        try:
            text = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("Unexpected response shape from the model provider.") from exc
        if not isinstance(text, str) or not text:
            raise LLMError("The model returned no text.")
        return text


def build_provider(settings: Settings) -> LLMProvider | None:
    """None when no provider is configured. Raises LLMError when the configuration is incomplete."""
    if not settings.llm_enabled:
        return None
    if not settings.llm_model:
        raise LLMError("LLM_MODEL is not set.")
    if settings.llm_provider == "anthropic":
        if not settings.llm_api_key:
            raise LLMError("LLM_API_KEY is not set.")
        return AnthropicProvider(settings.llm_api_key, settings.llm_model, settings.llm_timeout)
    base_url = settings.llm_base_url
    if not base_url:
        raise LLMError("LLM_BASE_URL is required for an openai_compatible provider.")
    parts = urlsplit(base_url)
    local = parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")
    if not base_url.startswith("https://") and not local:
        raise LLMError("LLM_BASE_URL must use https unless it points to this machine.")
    return OpenAICompatibleProvider(base_url, settings.llm_api_key, settings.llm_model, settings.llm_timeout)
