"""Unit tests for calls that return a trace."""

import json
import logging
import threading
from datetime import datetime
from unittest.mock import MagicMock, patch

import httpx
import openai
import pytest

from utils.llm import model_registry
from utils.llm.model_runs import ACTIVE_MODEL_RUNS, get_model_run
from utils.llm.traces import (
    TracedCallError,
    _utils_commit,
    add_options,
    without_secrets,
)

LATEST_RUN_BY_PROVIDER = {
    run.provider.name: run for run in sorted(ACTIVE_MODEL_RUNS, key=lambda run: run.release_date)
}
CHAT_RUN = LATEST_RUN_BY_PROVIDER["Z.ai"]
API_KEY = "api-key-marker-0123456789"
SAFETY_IDENTIFIER = "safety-identifier-marker-0123456789"


@pytest.fixture(autouse=True)
def fake_api_keys():
    """Give every provider the same fake key, and drop the clients built with it afterwards."""
    keys = dict.fromkeys(model_registry._PROVIDER_TO_CLASS.values(), API_KEY)
    model_registry._get_provider_instance.cache_clear()
    with patch.dict(model_registry._PROVIDER_API_KEYS, keys, clear=True):
        yield
    model_registry._get_provider_instance.cache_clear()


@pytest.fixture(autouse=True)
def no_waiting():
    """Skip the pauses between attempts, in utils and in the SDKs."""
    with patch("time.sleep"):
        yield


def _provider_server(*responses):
    """Answer each HTTP request with the next response, and the last one from then on."""
    remaining = list(responses)

    def respond(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        response = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        return response(request)

    return patch.object(httpx.HTTPTransport, "handle_request", respond)


def _stream(*chunks: dict) -> httpx.Response:
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def _chunk(delta: dict, finish_reason: str | None = None) -> dict:
    return {"id": "1", "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}


def _answer(request: httpx.Request) -> httpx.Response:
    return _stream(_chunk({"content": "*0."}), _chunk({"content": "42*"}, "stop"))


def _broken_stream(request: httpx.Request) -> httpx.Response:
    """Fail after the first chunk, which the SDK does not retry but utils does."""
    return _stream(
        _chunk({"reasoning_content": "Thinking"}),
        {"error": {"type": "server_error", "message": "try again"}},
    )


def _bad_request(request: httpx.Request) -> httpx.Response:
    return httpx.Response(400, json={"error": {"type": "invalid_request", "message": "no"}})


def test_retried_call_keeps_both_attempts():
    """A retried call should return the usual text, and what arrived in each attempt."""
    with _provider_server(_broken_stream, _answer):
        response = CHAT_RUN.get_response_with_trace("forecast")

    trace = response.trace
    assert response.text == "*0.42*"
    assert trace["provider"] == "Z.ai"
    assert trace["provider_model_id"] == CHAT_RUN.provider_model_id
    assert trace["model_run_key"] == CHAT_RUN.model_run_key

    failed, answered = trace["attempts"]
    assert failed["error"]["type"] == "APIError"
    assert failed["error"]["body"] == {"type": "server_error", "message": "try again"}
    assert failed["payloads"] == []
    assert answered["error"] is None
    (payload,) = answered["payloads"]
    assert payload["choices"][0]["message"] == {"content": "*0.42*"}

    # The chunk that arrived before the stream broke is kept too.
    deltas = [(c["attempt"], c["chunk"]["choices"][0]["delta"]) for c in response.chunks]
    assert deltas == [
        (0, {"reasoning_content": "Thinking"}),
        (1, {"content": "*0."}),
        (1, {"content": "42*"}),
    ]
    assert failed["first_chunk_seconds"] == response.chunks[0]["seconds"]
    assert answered["first_chunk_seconds"] == response.chunks[1]["seconds"]


def test_trace_times_are_utc_and_cover_every_attempt():
    """Times should be in order, from the start of the first attempt to the end of the last."""

    def slowly(respond):
        def respond_after_a_moment(request: httpx.Request) -> httpx.Response:
            threading.Event().wait(0.02)
            return respond(request)

        return respond_after_a_moment

    with _provider_server(slowly(_broken_stream), slowly(_answer)):
        trace = CHAT_RUN.get_response_with_trace("forecast").trace

    first, last = trace["attempts"]
    times = [first["started_at"], last["started_at"], trace["completed_at"]]
    times = [datetime.fromisoformat(time) for time in times]
    assert trace["started_at"] == first["started_at"]
    assert times == sorted(times)
    assert all(time.utcoffset().total_seconds() == 0 for time in times)
    assert first["duration_seconds"] >= 0.02
    assert last["duration_seconds"] >= 0.02
    assert trace["duration_seconds"] >= 0.04


def test_failed_call_raises_with_its_trace_and_the_provider_error():
    """A call that fails for good should still give the caller a trace to store."""
    with _provider_server(_bad_request), pytest.raises(TracedCallError) as excinfo:
        CHAT_RUN.get_response_with_trace("forecast")

    assert isinstance(excinfo.value.__cause__, openai.BadRequestError)
    assert str(excinfo.value) == f"BadRequestError: {excinfo.value.__cause__}"
    (attempt,) = excinfo.value.trace["attempts"]
    assert attempt["error"]["type"] == "BadRequestError"
    assert attempt["error"]["http_status"] == 400
    assert attempt["error"]["body"] == {"type": "invalid_request", "message": "no"}
    assert attempt["payloads"] == []


@pytest.mark.parametrize(
    ("chunk", "message"),
    [
        (_chunk({"reasoning_content": "Hm."}, "stop"), "did not include text content"),
        (_chunk({"content": "*0."}, "length"), "finish_reason='length'"),
    ],
    ids=["no-text", "cut-off"],
)
def test_streamed_response_that_cannot_be_used_is_kept(chunk, message):
    """A streamed response that is rejected should be in the trace and the chunks."""
    with (
        _provider_server(lambda request: _stream(chunk)),
        pytest.raises(TracedCallError, match=message) as excinfo,
    ):
        CHAT_RUN.get_response_with_trace("forecast")

    (sent,) = chunk["choices"]
    (payload,) = excinfo.value.trace["attempts"][0]["payloads"]
    (kept,) = payload["choices"]
    assert (kept["message"], kept["finish_reason"]) == (sent["delta"], sent["finish_reason"])
    assert [item["chunk"] for item in excinfo.value.chunks] == [chunk]


@pytest.mark.parametrize("provider_name", ["OpenAI", "Meta", "xAI"])
def test_incomplete_responses_api_response_is_kept(provider_name):
    """An incomplete response should be in the trace of the call it failed."""
    payload = {"id": "1", "status": "incomplete", "output": []}
    with (
        _provider_server(lambda request: httpx.Response(200, json=payload)),
        pytest.raises(TracedCallError, match="not completed") as excinfo,
    ):
        LATEST_RUN_BY_PROVIDER[provider_name].get_response_with_trace("forecast")

    assert excinfo.value.trace["attempts"][0]["payloads"] == [payload]


def test_google_response_without_text_is_kept():
    """A blocked Gemini response should be in the trace of the call it failed."""
    body = {"candidates": [{"finishReason": "SAFETY"}]}
    with (
        _provider_server(lambda request: httpx.Response(200, json=body)),
        pytest.raises(TracedCallError, match="did not include text") as excinfo,
    ):
        LATEST_RUN_BY_PROVIDER["Google"].get_response_with_trace("forecast")

    (payload,) = excinfo.value.trace["attempts"][0]["payloads"]
    assert payload == {"candidates": [{"finish_reason": "SAFETY"}]}


def test_refused_anthropic_message_is_kept():
    """A refused message should be in the trace and the chunks of the call it failed."""
    message = {"id": "1", "type": "message", "role": "assistant", "content": [], "usage": {}}
    events = [
        {"type": "message_start", "message": message},
        {"type": "message_delta", "delta": {"stop_reason": "refusal"}, "usage": {}},
        {"type": "message_stop"},
    ]
    body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    headers = {"content-type": "text/event-stream"}
    with (
        _provider_server(lambda request: httpx.Response(200, text=body, headers=headers)),
        pytest.raises(TracedCallError, match="refusal") as excinfo,
    ):
        LATEST_RUN_BY_PROVIDER["Anthropic"].get_response_with_trace("forecast")

    (payload,) = excinfo.value.trace["attempts"][0]["payloads"]
    assert payload["stop_reason"] == "refusal"
    assert [item["chunk"] for item in excinfo.value.chunks] == events


def test_text_is_the_same_with_and_without_a_trace():
    """Asking for a trace should not change the answer."""
    with _provider_server(_answer):
        text = CHAT_RUN.get_response("forecast")
        assert text == CHAT_RUN.get_response_with_trace("forecast").text


def test_added_options_never_change_a_declared_value():
    """A trace option should not be able to change the benchmark a run declares."""
    declared = {
        "reasoning": {"effort": "low", "summary": None},
        "include": ["a"],
        "tools": [{"type": "search", "search": {"engine": "x"}}, {"type": "code"}],
        "max_output_tokens": 100,
    }
    added = {
        "reasoning": {"effort": "high", "summary": "auto", "new": True},
        "include": ["a", "b"],
        "tools": [{"type": "search", "search": {"engine": "y", "results": True}}],
        "max_output_tokens": 5,
        "top_logprobs": 20,
    }

    assert add_options(declared, added) == {
        "reasoning": {"effort": "low", "summary": None, "new": True},
        "include": ["a", "b"],
        "tools": [{"type": "search", "search": {"engine": "x", "results": True}}, {"type": "code"}],
        "max_output_tokens": 100,
        "top_logprobs": 20,
    }


def test_only_a_traced_call_sends_trace_options():
    """`get_response` should keep sending exactly the declared options."""
    sent = []

    def record_and_answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["tools"])
        return _answer(request)

    with _provider_server(record_and_answer):
        CHAT_RUN.get_response("forecast")
        traced = CHAT_RUN.get_response_with_trace("forecast").trace
        untraced = CHAT_RUN.get_response_with_trace("forecast", use_trace_options=False).trace

    (tool,) = CHAT_RUN.options["tools"]
    with_results = {**tool, "web_search": {**tool["web_search"], "search_result": True}}
    assert sent == [[tool], [with_results], [tool]]
    assert traced["trace_options"] == CHAT_RUN.trace_options
    assert untraced["trace_options"] == {}


@pytest.mark.parametrize("run", LATEST_RUN_BY_PROVIDER.values(), ids=LATEST_RUN_BY_PROVIDER)
def test_no_secret_reaches_the_trace_of_a_failed_call(run):
    """Secrets should be redacted even when a provider's error message repeats them."""

    def repeat_the_request(request: httpx.Request) -> httpx.Response:
        sent = f"{dict(request.headers)} {request.content.decode()}"
        return httpx.Response(400, json={"error": {"code": 400, "status": "BAD", "message": sent}})

    options = {"safety_identifier": SAFETY_IDENTIFIER} if run.provider.name == "OpenAI" else {}
    with (
        patch.dict(run.options, options),
        _provider_server(repeat_the_request),
        pytest.raises(TracedCallError) as excinfo,
    ):
        run.get_response_with_trace("forecast")

    for text in (json.dumps(excinfo.value.trace), str(excinfo.value)):
        assert "[redacted]" in text
        assert API_KEY not in text
        assert SAFETY_IDENTIFIER not in text
    (attempt,) = excinfo.value.trace["attempts"]
    assert attempt["error"]["http_status"] == 400
    assert attempt["error"]["body"]
    sdk = {"Anthropic": "anthropic", "Google": "google-genai"}.get(run.provider.name, "openai")
    assert excinfo.value.trace["versions"]["sdk"] == sdk
    assert excinfo.value.trace["versions"]["sdk_version"]


def test_no_secret_reaches_the_trace_or_chunks_of_an_answer():
    """Secrets should be redacted wherever they appear in a response."""

    def repeat_the_key(request: httpx.Request) -> httpx.Response:
        return _stream(_chunk({"content": request.headers["authorization"]}, "stop"))

    with _provider_server(repeat_the_key):
        response = CHAT_RUN.get_response_with_trace("forecast")

    stored = json.dumps([response.trace, response.chunks])
    assert stored.count("Bearer [redacted]") == 2
    assert API_KEY not in stored


def test_key_stored_with_a_newline_is_redacted():
    """Google's SDK strips the key before sending it, so the sent form should be redacted."""
    run = LATEST_RUN_BY_PROVIDER["Google"]
    keys = {model_registry.GoogleProvider: f"{API_KEY}\n"}

    def repeat_the_key(request: httpx.Request) -> httpx.Response:
        message = request.headers["x-goog-api-key"]
        return httpx.Response(400, json={"error": {"code": 400, "message": message}})

    with (
        patch.dict(model_registry._PROVIDER_API_KEYS, keys),
        _provider_server(repeat_the_key),
        pytest.raises(TracedCallError) as excinfo,
    ):
        run.get_response_with_trace("forecast")

    assert API_KEY not in json.dumps(excinfo.value.trace)


def test_redacting_changes_only_text():
    """A secret made of digits should not damage a number that contains it."""
    value = {"created": 1766412345, "none": None, "list": [True, 1.5]}
    secret = {"text": "id 17664123", "key 17664123": 1}

    redacted = without_secrets({**value, **secret}, ["17664123"])

    assert redacted == {**value, "text": "id [redacted]", "key [redacted]": 1}


def test_plain_call_records_nothing():
    """`get_response` should not run the recording code at all."""
    with (
        _provider_server(_answer),
        patch("utils.llm.providers.openai_compatible_chat.as_sent") as as_sent,
        patch("utils.llm.providers.openai_compatible_chat.rebuild_completion") as rebuild,
    ):
        assert CHAT_RUN.get_response("forecast") == "*0.42*"

    as_sent.assert_not_called()
    rebuild.assert_not_called()


def test_recording_failure_does_not_lose_the_answer():
    """An answer should come back even when its payload cannot be recorded."""
    with (
        _provider_server(_answer),
        patch(
            "utils.llm.providers.openai_compatible_chat.rebuild_completion",
            side_effect=ValueError("odd response"),
        ),
    ):
        response = CHAT_RUN.get_response_with_trace("forecast")

    (attempt,) = response.trace["attempts"]
    assert response.text == "*0.42*"
    assert attempt["recording_errors"] == ["payload: ValueError: odd response"]
    assert len(response.chunks) == 2


def test_chunk_that_cannot_be_recorded_does_not_lose_the_answer():
    """An answer should come back even when its chunks cannot be recorded."""
    with (
        _provider_server(_answer),
        patch(
            "utils.llm.providers.openai_compatible_chat.as_sent",
            side_effect=ValueError("odd chunk"),
        ),
    ):
        response = CHAT_RUN.get_response_with_trace("forecast")

    assert response.text == "*0.42*"
    assert response.trace["attempts"][0]["recording_errors"] == ["chunk: ValueError: odd chunk"]


def test_error_that_cannot_be_recorded_is_still_raised():
    """The caller should get the provider's error even when its details cannot be recorded."""
    with (
        _provider_server(_bad_request),
        patch("utils.llm.traces._error_record", side_effect=ValueError("odd error")),
        pytest.raises(TracedCallError) as excinfo,
    ):
        CHAT_RUN.get_response_with_trace("forecast")

    assert isinstance(excinfo.value.__cause__, openai.BadRequestError)
    (attempt,) = excinfo.value.trace["attempts"]
    assert attempt["error"] == {"type": "BadRequestError"}
    assert attempt["recording_errors"] == ["error: ValueError: odd error"]


def test_interrupt_while_recording_is_not_swallowed():
    """Stopping the program should also work in the middle of recording."""
    rebuild = "utils.llm.providers.openai_compatible_chat.rebuild_completion"
    with (
        _provider_server(_answer),
        patch(rebuild, side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        CHAT_RUN.get_response_with_trace("forecast")


def test_chat_response_that_is_not_a_stream_is_kept():
    """An error message sent instead of a stream has no chunks, so its body should be kept."""
    body = {"error": {"message": "quota exceeded"}}
    with (
        _provider_server(lambda request: httpx.Response(200, json=body)),
        pytest.raises(TracedCallError, match="did not include text content") as excinfo,
    ):
        CHAT_RUN.get_response_with_trace("forecast")

    (payload,) = excinfo.value.trace["attempts"][0]["payloads"]
    assert json.loads(payload["body"]) == body


def test_trace_failure_does_not_lose_the_answer():
    """An answer should come back even when no trace can be built."""
    with (
        _provider_server(_answer),
        patch("utils.llm.traces._versions", side_effect=ValueError),
    ):
        response = CHAT_RUN.get_response_with_trace("forecast")

    assert response.text == "*0.42*"
    assert response.trace["trace_error"] == "ValueError"


def test_error_page_is_kept_without_hiding_the_error():
    """A 200 response that is not JSON should fail as it does without a trace, and be kept."""
    run = LATEST_RUN_BY_PROVIDER["OpenAI"]
    page = "<html>Maintenance</html>"

    def error_page(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=page, headers={"content-type": "text/html"})

    with _provider_server(error_page), pytest.raises(RuntimeError) as plain:
        run.get_response("forecast")
    with _provider_server(error_page), pytest.raises(TracedCallError) as traced:
        run.get_response_with_trace("forecast")

    assert str(traced.value.__cause__) == str(plain.value)
    assert traced.value.trace["attempts"][0]["payloads"] == [{"body": page}]


def test_keyboard_interrupt_is_not_turned_into_a_trace():
    """Stopping the program should stop it, not be reported as a failed call."""
    interrupt = MagicMock(side_effect=KeyboardInterrupt)

    with _provider_server(interrupt), pytest.raises(KeyboardInterrupt):
        CHAT_RUN.get_response_with_trace("forecast")


def test_utils_commit_comes_from_the_git_install():
    """Installing from git should record the commit, which pip saves next to the package."""
    direct_url = json.dumps({"url": "https://example.test", "vcs_info": {"commit_id": "abc123"}})
    _utils_commit.cache_clear()
    with patch("utils.llm.traces.metadata.distribution") as distribution:
        distribution.return_value.read_text.return_value = direct_url
        assert _utils_commit() == "abc123"
    _utils_commit.cache_clear()


def test_request_log_names_the_options_without_their_values(caplog):
    """The safety identifier comes from a secret store, so it should not be logged."""
    caplog.set_level(logging.DEBUG, logger="utils")
    run = get_model_run("gpt-6.1-terra-run-variant-02")

    with (
        patch.dict(run.options, {"safety_identifier": SAFETY_IDENTIFIER}),
        _provider_server(_bad_request),
        pytest.raises(TracedCallError),
    ):
        run.get_response_with_trace("forecast")

    assert "'safety_identifier'" in caplog.text
    assert SAFETY_IDENTIFIER not in caplog.text
