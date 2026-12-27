"""Qwen Qwen3-Embedding-8B via OpenRouter."""

from __future__ import annotations

from pykissembed_cloud.providers._openai_compat import OpenAICompatProvider


class QwenProvider(OpenAICompatProvider):
    """``qwen/qwen3-embedding-8b`` routed through OpenRouter."""

    name: str = "qwen"
    model_id: str = "qwen/qwen3-embedding-8b"
    schema_version: str = "1"
    max_tokens: int = 32000
    batch_size: int = 32


__all__ = ["QwenProvider"]
