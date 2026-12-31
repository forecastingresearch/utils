"""Shared base for providers that stream through an OpenAI-compatible chat completions API."""

from __future__ import annotations

from typing import Any, ClassVar, Dict

from openai import OpenAI  # type: ignore[import]

from ..traces import Attempt, as_sent
from ..utils import TransientProviderError
from .base import BaseLLMProvider

# Message fields whose text arrives in pieces, to be joined in order.
_TEXT_FIELDS = ("content", "reasoning_content")


def rebuild_completion(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Return one chat completion put together from its stream chunks.

    Text is joined in order. Any other field has the last value sent, so earlier values, such as
    DeepSeek's search progress updates, are only in the trace's chunks.

    The SDK's `ChatCompletionStreamState` is not used because it drops fields it does not know,
    joins a `role` that Z.ai repeats in every chunk, and raises on some unknown list fields.
    """
    completion: dict[str, Any] = {}
    choices: dict[int, dict[str, Any]] = {}
    messages: dict[int, dict[str, Any]] = {}
    text_pieces: dict[tuple[int, str], list[str]] = {}
    for chunk in chunks:
        _keep_last(completion, chunk, skip=("choices",))
        for choice in chunk.get("choices") or []:
            index = choice.get("index", 0)
            delta = choice.get("delta") or {}
            _keep_last(choices.setdefault(index, {"index": index}), choice, skip=("delta",))
            _keep_last(messages.setdefault(index, {}), delta, skip=())
            for name in _TEXT_FIELDS:
                if isinstance(delta.get(name), str):
                    text_pieces.setdefault((index, name), []).append(delta[name])
    for (index, name), pieces in text_pieces.items():
        messages[index][name] = "".join(pieces)
    rebuilt = [{**choice, "message": messages[index]} for index, choice in choices.items()]
    return {**completion, "choices": rebuilt}


def _unstreamed_body(stream: Any) -> dict[str, Any] | None:
    """Return the body of a response that is not a stream, such as an error message, or None.

    The SDK finds no chunks in such a body, so it would otherwise be lost.
    """
    if "text/event-stream" in stream.response.headers.get("content-type", ""):
        return None
    return {"body": stream.response.read().decode(errors="replace")}


def _keep_last(rebuilt: dict[str, Any], sent: dict[str, Any], *, skip: tuple[str, ...]) -> None:
    """Copy sent fields into `rebuilt`; a null never replaces a value already there."""
    for name, value in sent.items():
        if name not in skip and (value is not None or name not in rebuilt):
            rebuilt[name] = value


class OpenAICompatibleChatProvider(BaseLLMProvider):
    """LLM provider that streams chat completions from an OpenAI-compatible API.

    Subclasses set `provider_name` (used in error messages), `api_base_url`, and
    `retry_message`.
    """

    sdk_package = "openai"
    provider_name: ClassVar[str]
    api_base_url: ClassVar[str]

    def __init__(self, *, api_key: str | None = None, default_wait_time: int | None = None) -> None:
        """Instantiate the OpenAI SDK client against this provider's base URL.

        Args:
            api_key: Provider API key. If None, an error will be raised.
            default_wait_time: Optional custom backoff interval.

        Raises:
            ValueError: If api_key is None.
        """
        super().__init__(default_wait_time=default_wait_time)
        if api_key is None:
            raise ValueError(
                f"API key required for {type(self).__name__}. "
                "Call configure_api_keys() or provide api_key parameter."
            )
        self._chat_client = OpenAI(api_key=api_key, base_url=self.api_base_url)

    def _call_model(
        self, *, model_id: str, prompt: str, options: dict[str, Any], attempt: Attempt
    ) -> str:
        # Stream so that long thinking phases keep bytes flowing on the connection: a
        # non-streamed request buffers the whole completion server-side, and intermediaries
        # drop the idle connection before it arrives. Server-side tools (for example Z.ai's
        # built-in `web_search`) feed the same stream, so no client tool loop is needed.
        request_payload: Dict[str, Any] = {
            **options,
            "model": model_id,
            "messages": [
                {"role": "user", "content": prompt},
            ],
            "stream": True,
        }

        stream = self._chat_client.chat.completions.create(**request_payload)
        attempt.record_chunk(_unstreamed_body, stream)
        content_parts = []
        finish_reason = None
        for chunk in stream:
            attempt.record_chunk(as_sent, chunk)
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason
            if choice.delta.content:
                content_parts.append(choice.delta.content)
        attempt.record_payload(rebuild_completion, attempt.current_chunks())

        # Only an explicit reason other than `stop` fails the call: `length` is a truncated
        # answer, Z.ai also reports `sensitive`, `model_context_window_exceeded` and
        # `network_error`, and DeepSeek also reports `content_filter`,
        # `insufficient_system_resource` and `aborted`. A stream with no reason at all still
        # returns its text, as before; whether Moonshot always sends one has not been checked
        # against the live API.
        if finish_reason in ("network_error", "insufficient_system_resource"):
            # The provider's own failure, not the request's, so the retry loop may try again.
            raise TransientProviderError(
                f"{self.provider_name} stopped {model_id} with finish_reason={finish_reason!r}; "
                "the answer is not complete."
            )
        if finish_reason not in (None, "stop"):
            raise RuntimeError(
                f"{self.provider_name} stopped {model_id} with finish_reason={finish_reason!r}; "
                "the answer is not complete."
            )

        content = "".join(content_parts).strip()
        if not content:
            raise RuntimeError(f"{self.provider_name} response did not include text content.")
        return content
