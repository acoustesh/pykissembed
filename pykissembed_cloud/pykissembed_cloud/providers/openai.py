"""OpenAI text-embedding-3-large via OpenRouter."""

from __future__ import annotations

from pykissembed_cloud.providers._openai_compat import OpenAICompatProvider


class OpenAIProvider(OpenAICompatProvider):
    """``openai/text-embedding-3-large`` routed through OpenRouter."""

    name: str = "openai"
    model_id: str = "openai/text-embedding-3-large"
    schema_version: str = "1"
    max_tokens: int = 8191
    batch_size: int = 100


__all__ = ["OpenAIProvider"]
