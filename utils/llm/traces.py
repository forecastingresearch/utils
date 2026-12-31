"""Traces: a JSON-ready record of what happened during one LLM call."""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from importlib import metadata
from typing import Any, Callable, Iterable, Iterator

TRACE_SCHEMA_VERSION = 1

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Attempt:
    """One try at a call, holding what the provider sent even when the try fails.

    Recording never raises, because an answer is worth more than its trace. A failure to record
    is noted in `recording_errors` instead.

    Attributes:
        recording: Whether to record anything. False for calls that return no trace.
        payloads: The provider's full responses as JSON-ready dicts, one per API response.
        chunks: Every chunk of a streamed response, with the index of the payload it belongs to
            and the seconds since the try started. A backup for checking `payloads`.
        recording_errors: What could not be recorded, and why.
        error: The record of why the try failed, or None.
    """

    recording: bool = True
    payloads: list[dict[str, Any]] = field(default_factory=list)
    chunks: list[dict[str, Any]] = field(default_factory=list)
    recording_errors: list[str] = field(default_factory=list)
    error: dict[str, Any] | None = None
    started_at: datetime = field(default_factory=_utc_now)
    duration_seconds: float = 0.0
    _clock: float = field(default_factory=time.monotonic, repr=False)

    def record_payload(self, build: Callable[..., dict[str, Any]], *args: Any) -> None:
        """Record the full response that `build(*args)` returns, after all of its chunks."""
        if not self.recording:
            return
        payload: dict[str, Any] = {}  # Keeps the place of a response that cannot be recorded.
        with self._noting_errors("payload"):
            payload = build(*args)
        self.payloads.append(payload)

    def record_chunk(self, build: Callable[..., dict[str, Any] | None], *args: Any) -> None:
        """Record the chunk that `build(*args)` returns, unless it returns None."""
        if not self.recording:
            return
        with self._noting_errors("chunk"):
            chunk = build(*args)
            if chunk is not None:
                seconds = self._seconds_so_far()
                self.chunks.append(
                    {"payload": len(self.payloads), "seconds": seconds, "chunk": chunk}
                )

    def current_chunks(self) -> list[dict[str, Any]]:
        """Return the chunks received so far of the response that is still arriving."""
        return [item["chunk"] for item in self.chunks if item["payload"] == len(self.payloads)]

    def record_error(self, error: Exception) -> None:
        """Record why the try failed."""
        if not self.recording:
            return
        self.error = {"type": type(error).__name__}
        with self._noting_errors("error"):
            self.error = _error_record(error)

    def finish(self) -> None:
        """Record how long the try took."""
        self.duration_seconds = self._seconds_so_far()

    def record(self) -> dict[str, Any]:
        """Return the record of this try, without its chunks."""
        return {
            "started_at": self.started_at.isoformat(),
            "duration_seconds": self.duration_seconds,
            "first_chunk_seconds": self.chunks[0]["seconds"] if self.chunks else None,
            "error": self.error,
            "payloads": self.payloads,
            "recording_errors": self.recording_errors,
        }

    def _seconds_so_far(self) -> float:
        return round(time.monotonic() - self._clock, 3)

    @contextmanager
    def _noting_errors(self, what: str) -> Iterator[None]:
        try:
            yield
        except Exception as exc:  # noqa: BLE001 - recording must not fail the call
            note = f"{what}: {type(exc).__name__}: {exc}"
            if note not in self.recording_errors:
                self.recording_errors.append(note)
                logger.warning("Could not record the %s of an LLM call: %s", what, type(exc))


def as_sent(sdk_object: Any) -> dict[str, Any]:
    """Return an OpenAI or Anthropic SDK object as the JSON that the provider sent.

    `exclude_unset` keeps exactly the fields that were sent, including fields the installed SDK
    does not know. `warnings=False` silences notices about values outside the SDK's types, which
    some xAI responses trigger; the values themselves are kept.
    """
    return sdk_object.model_dump(mode="json", exclude_unset=True, warnings=False)


@dataclass(frozen=True)
class ResponseWithTrace:
    """The answer to one call, with the record of how it was produced.

    Attributes:
        text: The model's answer, exactly as `get_response` returns it.
        trace: The JSON-ready record that `build_trace` describes.
        chunks: Every chunk of a streamed call, as `all_chunks` returns them. Kept apart from the
            trace because it is only a backup for checking the payloads.
    """

    text: str
    trace: dict[str, Any]
    chunks: list[dict[str, Any]]


class TracedCallError(RuntimeError):
    """A traced call failed.

    `trace` and `chunks` are the same as on `ResponseWithTrace`. `__cause__` is the provider's
    error, which is not redacted.
    """

    def __init__(self, message: str, trace: dict[str, Any], chunks: list[dict[str, Any]]) -> None:
        """Store what is known about the failed call."""
        super().__init__(message, trace, chunks)
        self.trace = trace
        self.chunks = chunks

    def __str__(self) -> str:
        """Return the message alone, because a trace is too long to print."""
        return self.args[0]


def build_trace(
    *,
    provider_name: str,
    provider_model_id: str,
    model_run_key: str | None,
    trace_options: dict[str, Any],
    sdk_package: str,
    attempts: list[Attempt],
    secrets: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the trace and the chunks of one finished call, with `secrets` redacted.

    `trace_options` are the ones the call sent. `attempts` has one entry per try, in order. Each
    holds its `payloads`, the provider's full responses with its own field names. The last one's
    `error` is null when the call succeeded. Each chunk has the index of its attempt.

    Like recording, this never raises. If the attempts cannot be turned into a trace, the trace
    has a `trace_error` in their place.
    """
    trace = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "provider": provider_name,
        "provider_model_id": provider_model_id,
        "model_run_key": model_run_key,
        "trace_options": trace_options,
    }
    try:
        first, last = attempts[0], attempts[-1]
        completed_at = last.started_at + timedelta(seconds=last.duration_seconds)
        trace |= {
            "started_at": first.started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "duration_seconds": round((completed_at - first.started_at).total_seconds(), 3),
            "attempts": [attempt.record() for attempt in attempts],
            "versions": _versions(sdk_package),
        }
        chunks = [
            {"attempt": index, **chunk}
            for index, attempt in enumerate(attempts)
            for chunk in attempt.chunks
        ]
        return without_secrets(trace, secrets), without_secrets(chunks, secrets)
    except Exception as exc:  # noqa: BLE001 - an answer is worth more than its trace
        logger.warning("Could not build the trace of an LLM call: %s", type(exc))
        trace.pop("attempts", None)
        return without_secrets({**trace, "trace_error": type(exc).__name__}, secrets), []


def add_options(options: dict[str, Any], added: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `options` with `added` filled in, never changing a value already there.

    Nested settings are filled in the same way, a tool is matched by its `type`, and other list
    items are appended.
    """
    combined = deepcopy(options)
    for name, value in added.items():
        declared = combined.get(name)
        if name not in combined:
            combined[name] = deepcopy(value)
        elif isinstance(declared, dict) and isinstance(value, dict):
            combined[name] = add_options(declared, value)
        elif name == "tools":
            extra_by_type = {tool["type"]: tool for tool in value}
            combined[name] = [
                add_options(tool, extra_by_type.get(tool.get("type"), {})) for tool in declared
            ]
        elif isinstance(declared, list) and isinstance(value, list):
            combined[name] = [*declared, *(item for item in value if item not in declared)]
    return combined


def without_secrets(value: Any, secrets: Iterable[str]) -> Any:
    """Return a JSON-ready copy of `value` with every secret in its text replaced."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, dict):
        return {
            without_secrets(str(key), secrets): without_secrets(item, secrets)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [without_secrets(item, secrets) for item in value]
    text = str(value)
    for secret in secrets:
        text = text.replace(secret, "[redacted]")
    return text


def _error_record(error: Exception) -> dict[str, Any]:
    """Return the facts of an error, never the error itself.

    SDK errors hold the HTTP request, whose headers include the API key.
    """
    status = getattr(error, "status_code", None)
    if status is None and isinstance(getattr(error, "code", None), int):
        status = error.code  # google-genai
    return {
        "type": type(error).__name__,
        "message": str(error),
        "http_status": status,
        # `details` is google-genai's name for the body.
        "body": getattr(error, "body", None) or getattr(error, "details", None),
    }


def _versions(sdk_package: str) -> dict[str, str | None]:
    """Return the versions that produced a trace, with None for one that cannot be read."""
    try:
        sdk_version = metadata.version(sdk_package)
    except metadata.PackageNotFoundError:
        sdk_version = None
    return {"sdk": sdk_package, "sdk_version": sdk_version, "utils_commit": _utils_commit()}


@lru_cache(maxsize=None)
def _utils_commit() -> str | None:
    """Return the git commit utils was installed from, or None for a local install.

    The package version is not useful here because it does not change between commits.
    """
    try:
        direct_url = metadata.distribution("fri-utils").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    return json.loads(direct_url or "{}").get("vcs_info", {}).get("commit_id")
