"""Helpers for invoking DeepSeek models with retry support."""

from __future__ import annotations

from .openai_compatible_chat import OpenAICompatibleChatProvider

DEEPSEEK_API_BASE_URL = "https://api.deepseek.com"


class DeepSeekProvider(OpenAICompatibleChatProvider):
    """LLM provider that wraps DeepSeek's OpenAI-compatible chat completions API."""

    provider_name = "DeepSeek"
    api_base_url = DEEPSEEK_API_BASE_URL
    retry_message = "DeepSeek API request failed."
