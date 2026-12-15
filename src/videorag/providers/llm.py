"""Text-generation providers. Pick one via settings.llm_provider.

Every call returns token counts and latency next to the text, so later steps can track cost and
benchmark local vs paid models on the same eval set.
"""

import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from videorag.config import Settings


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


class LLMUnavailable(RuntimeError):
    """The LLM backend cannot be reached or does not have the requested model."""


class LLM(Protocol):
    name: str

    def generate(self, system: str, user: str) -> LLMResult:
        """One non-streaming chat turn: system prompt + user message -> assistant text."""
        ...


class OllamaLLM:
    """Local models through Ollama's /api/chat (https://github.com/ollama/ollama/blob/main/docs/api.md)."""

    def __init__(
        self,
        model: str,
        url: str = "http://localhost:11434",
        num_ctx: int = 8192,
        temperature: float = 0.0,
        max_tokens: int = 768,
        seed: int = 0,
        timeout_s: float = 300.0,
    ):
        self.name = model
        self._url = url.rstrip("/")
        # num_ctx: Ollama's default window is small and it truncates longer prompts WITHOUT an
        # error, which would silently drop retrieved sources. Always set it explicitly.
        self._options = {
            "num_ctx": num_ctx,
            "temperature": temperature,
            "num_predict": max_tokens,
            "seed": seed,  # with temperature 0 this makes eval runs repeatable
        }
        self._client = httpx.Client(timeout=timeout_s)

    def generate(self, system: str, user: str) -> LLMResult:
        body = {
            "model": self.name,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": self._options,
        }
        t0 = time.perf_counter()
        try:
            r = self._client.post(f"{self._url}/api/chat", json=body)
        except httpx.ConnectError as e:
            raise LLMUnavailable(
                f"Cannot reach Ollama at {self._url}. Start it with: ollama serve"
            ) from e
        if r.status_code == 404:
            raise LLMUnavailable(f"Ollama has no model {self.name!r}. Run: ollama pull {self.name}")
        r.raise_for_status()
        data = r.json()
        return LLMResult(
            text=data["message"]["content"].strip(),
            model=self.name,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            latency_s=time.perf_counter() - t0,
        )


def get_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "ollama":
        return OllamaLLM(
            settings.llm_model,
            url=settings.ollama_url,
            num_ctx=settings.llm_num_ctx,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    raise ValueError(f"Unknown LLM provider: {settings.llm_provider!r}")
