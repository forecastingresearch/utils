"""Base helpers for LLM providers with shared retry semantics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Final

from ..traces import Attempt
from ..utils import get_response_with_retry

_DEFAULT_WAIT_TIME_SECONDS: Final[int] = 30


class BaseLLMProvider(ABC):
    """Abstract base provider that wraps provider-specific API calls with retry logic."""

    retry_message: str = "LLM provider request failed."
    # Name of the installed package that calls the provider, recorded in traces.
    sdk_package: str

    def __init__(self, *, default_wait_time: int | None = None) -> None:
        """Initialize the provider with an optional custom backoff interval."""
        self._default_wait_time = default_wait_time or _DEFAULT_WAIT_TIME_SECONDS

    def get_response(
        self,
        *,
        model_id: str,
        prompt: str,
        options: dict[str, Any],
        attempts: list[Attempt] | None = None,
    ) -> str:
        """Return the provider response for a prompt, retrying on provider errors.

        Each attempt is appended to `attempts` when it is given, so the caller also has what the
        provider sent during the ones that failed.
        """

        def api_call() -> str:
            attempt = Attempt(recording=attempts is not None)
            if attempts is not None:
                attempts.append(attempt)
            try:
                return self._call_model(
                    model_id=model_id, prompt=prompt, options=options, attempt=attempt
                )
            except Exception as exc:
                attempt.record_error(exc)
                raise
            finally:
                attempt.finish()

        return get_response_with_retry(
            api_call,
            self._default_wait_time,
            self.retry_message,
        )

    @abstractmethod
    def _call_model(
        self, *, model_id: str, prompt: str, options: dict[str, Any], attempt: Attempt
    ) -> str:
        """Execute a request against the underlying provider and return the answer's text.

        Implementations record what the provider sends on `attempt` as it arrives and before
        checking it, so that it is kept when the call fails.
        """
