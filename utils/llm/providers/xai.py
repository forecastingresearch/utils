"""Helpers for invoking xAI models with retry support."""

from __future__ import annotations

from typing import Any, Dict

import openai

from ..traces import Attempt
from .base import BaseLLMProvider
from .openai import raise_unless_completed, response_payload


class XAIProvider(BaseLLMProvider):
    """LLM provider that wraps calls to the xAI Responses API."""

    retry_message = "xAI API request failed."
    sdk_package = "openai"

    def __init__(self, *, api_key: str | None = None, default_wait_time: int | None = None) -> None:
        """Instantiate the xAI client using the provided API key.

        Args:
            api_key: xAI API key. If None, an error will be raised.
            default_wait_time: Optional custom backoff interval.

        Raises:
            ValueError: If api_key is None.
        """
        super().__init__(default_wait_time=default_wait_time)
        if api_key is None:
            raise ValueError(
                "API key required for XAIProvider. "
                "Call configure_api_keys() or provide api_key parameter."
            )
        self._xai_client = openai.OpenAI(
            api_key=api_key,
            base_url="https://api.x.ai/v1",
        )

    def _call_model(
        self, *, model_id: str, prompt: str, options: dict[str, Any], attempt: Attempt
    ) -> str:
        request_payload: Dict[str, Any] = {
            **options,
            "model": model_id,
            "input": prompt,
        }

        response = self._xai_client.responses.create(**request_payload)
        attempt.record_payload(response_payload, response)

        raise_unless_completed(response, provider_name="xAI", model_id=model_id)

        # output_text is the text of the response in reasoning models
        output_text = getattr(response, "output_text", "")
        if isinstance(output_text, str):
            return output_text.strip()

        return str(output_text)
