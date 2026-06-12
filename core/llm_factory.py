"""
LLM factory.

Centralises model construction so every agent gets the right client
without knowing which provider is backing it.  Supports Groq-hosted
open-source models only — free tier available at console.groq.com.

  - llama-3.1-8b-instant       (fast, lightweight)
  - llama-3.3-70b-versatile    (best quality, recommended default)
  - qwen/qwen3-32b             (strong reasoning)
  - openai/gpt-oss-120b        (highest capability)

Adding a new Groq model means adding one entry to MODEL_LABELS.
"""

from __future__ import annotations

import os
from functools import lru_cache

from langchain_groq import ChatGroq
from langchain_core.language_models.chat_models import BaseChatModel

# Friendly labels shown in the UI drop-down
MODEL_LABELS: dict[str, str] = {
    "llama-3.1-8b-instant":    "Llama 3.1 8B Instant (Groq)",
    "llama-3.3-70b-versatile": "Llama 3.3 70B Versatile (Groq)",
    "qwen/qwen3-32b":          "Qwen3 32B (Groq)",
    "openai/gpt-oss-120b":     "GPT-OSS 120B (Groq)",
}


@lru_cache(maxsize=8)
def get_llm(model_id: str, temperature: float = 0.3) -> BaseChatModel:
    """Return a cached ChatGroq instance for the given model_id."""
    if model_id not in MODEL_LABELS:
        raise ValueError(f"Unknown model: {model_id!r}. Choose from {list(MODEL_LABELS)}")

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. Get a free key at https://console.groq.com"
        )

    return ChatGroq(model=model_id, temperature=temperature, api_key=api_key)
