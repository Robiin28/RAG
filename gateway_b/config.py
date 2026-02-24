from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMSettings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    llm_model: str = os.getenv("LLM_MODEL", "llama3.1:8b-instruct")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:11434")
    ollama_model_fallback: str = os.getenv("OLLAMA_MODEL_FALLBACK", "llama3.1:8b")

    @property
    def fast_model(self) -> str:
        return os.getenv("FAST_MODEL", self.llm_model)

    @property
    def strong_model(self) -> str:
        return os.getenv("STRONG_MODEL", self.llm_model)


settings = LLMSettings()
