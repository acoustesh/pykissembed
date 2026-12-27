"""Google gemini-embedding-2 via OpenRouter."""

from __future__ import annotations

from typing import ClassVar

from pykissembed_cloud.providers._openai_compat import OpenAICompatProvider


class GeminiProvider(OpenAICompatProvider):
    """``google/gemini-embedding-2`` routed through OpenRouter."""

    name: str = "gemini"
    model_id: str = "google/gemini-embedding-2"
    schema_version: str = "1"
    max_tokens: int = 8000  # model limit is 8192; prefix adds a few tokens
    batch_size: int = 100
    # gemini-embedding-2 selects the task by text prefix, not a request field.
    input_prefix: ClassVar[str] = "task: sentence similarity | query: "


__all__ = ["GeminiProvider"]
