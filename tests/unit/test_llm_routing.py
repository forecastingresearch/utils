"""Unit tests for LLM provider routing."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from utils.llm.lab_registry import LABS
from utils.llm.provider_registry import PROVIDERS, Provider


def test_labs_have_display_names():
    """Lab registry names should be display-ready."""
    assert LABS["DeepSeek"].name == "DeepSeek"
    assert LABS["OpenAI"].name == "OpenAI"
    assert LABS["Moonshot"].name == "Moonshot AI"
    assert LABS["MiniMax"].name == "MiniMax"
    assert "Google" not in LABS
    assert LABS["Google DeepMind"].name == "Google DeepMind"


def test_provider_registry_contains_supported_api_routes():
    """Provider registry should describe API routes separately from labs."""
    assert PROVIDERS["Together"].name == "Together"
    assert PROVIDERS["Anthropic"].name == "Anthropic"
    assert PROVIDERS["Moonshot AI"].name == "Moonshot AI"
    assert PROVIDERS["Moonshot AI"].key_name == "moonshot_ai"
    assert PROVIDERS["Meta"].name == "Meta"
    assert PROVIDERS["Meta"].key_name == "meta"
    assert PROVIDERS["Z.ai"].name == "Z.ai"
    assert PROVIDERS["Z.ai"].key_name == "zai"


def test_get_response_routes_by_provider_and_preserves_options():
    """The public router should pass provider, model ID, prompt, and options unchanged."""
    from utils.llm import model_registry
    from utils.llm.model_registry import TogetherProvider

    observed: dict[str, Any] = {}
    options = {"temperature": 0, "tools": [{"type": "web_search"}]}

    class FakeProvider:
        def get_response(
            self,
            *,
            model_id: str,
            prompt: str,
            options: dict[str, Any],
        ) -> str:
            observed["model_id"] = model_id
            observed["prompt"] = prompt
            observed["options"] = options
            return "forecast text"

    with patch.object(
        model_registry,
        "_get_provider_instance",
        return_value=FakeProvider(),
    ) as mock_get_provider_instance:
        response = model_registry.get_response(
            PROVIDERS["Together"],
            "deepseek-ai/DeepSeek-V3.1",
            "forecast prompt",
            options,
        )

    assert response == "forecast text"
    mock_get_provider_instance.assert_called_once_with(TogetherProvider)
    assert observed["prompt"] == "forecast prompt"
    assert observed == {
        "model_id": "deepseek-ai/DeepSeek-V3.1",
        "prompt": "forecast prompt",
        "options": options,
    }


def test_model_get_response_routes_provider_model_id_and_options():
    """Model routing should call providers through the public final interface."""
    from utils.llm import model_registry
    from utils.llm.model_registry import Model

    observed: dict[str, Any] = {}
    options = {"temperature": 0, "max_tokens": 128}
    model = Model(
        model_key="reasoning-model",
        provider_model_id="reasoning-model",
        provider=PROVIDERS["OpenAI"],
        lab=LABS["OpenAI"],
        manual_release_date=date(2026, 1, 1),
    )

    class FakeProvider:
        def get_response(
            self,
            *,
            model_id: str,
            prompt: str,
            options: dict[str, Any],
        ) -> str:
            observed["model_id"] = model_id
            observed["prompt"] = prompt
            observed["options"] = options
            return "reasoning text"

    with patch.object(model_registry, "_get_provider_instance", return_value=FakeProvider()):
        response = model.get_response("forecast prompt", options=options)

    assert response == "reasoning text"
    assert observed == {
        "model_id": model.provider_model_id,
        "prompt": "forecast prompt",
        "options": options,
    }


def test_validate_provider_keys_uses_providers_not_labs():
    """Provider key validation should not require a key for third-party model-making labs."""
    from utils.llm.model_registry import (
        _PROVIDER_API_KEYS,
        configure_api_keys,
        validate_provider_keys,
    )

    _PROVIDER_API_KEYS.clear()
    configure_api_keys(together="test-together")

    validate_provider_keys([PROVIDERS["Together"]])
    _PROVIDER_API_KEYS.clear()


def test_validate_provider_keys_reports_missing_provider():
    """Missing API provider keys should raise a clear error."""
    from utils.llm.model_registry import (
        _PROVIDER_API_KEYS,
        configure_api_keys,
        validate_provider_keys,
    )

    _PROVIDER_API_KEYS.clear()
    configure_api_keys()

    with pytest.raises(ValueError, match="Together"):
        validate_provider_keys([PROVIDERS["Together"]])


def test_validate_provider_keys_rejects_non_provider_objects():
    """Provider key validation should fail clearly for old model-based inputs."""
    from utils.llm.model_registry import MODELS, validate_provider_keys

    with pytest.raises(TypeError, match="Provider"):
        validate_provider_keys([MODELS[0]])  # type: ignore[list-item]


def test_provider_name_lookup_accepts_provider_objects_only():
    """Provider routing should not accidentally accept labs as providers."""
    from utils.llm.model_registry import get_response

    with pytest.raises(TypeError, match="Provider"):
        get_response(
            provider=LABS["DeepSeek"],  # type: ignore[arg-type]
            model_id="deepseek-ai/DeepSeek-V3.1",
            prompt="forecast prompt",
            options={},
        )


def test_get_response_reports_unsupported_provider():
    """Provider routing should reject providers outside the supported route registry."""
    from utils.llm.model_registry import get_response

    unsupported_provider = Provider(name="Unsupported", key_name="unsupported")

    with pytest.raises(ValueError, match="Unsupported"):
        get_response(
            provider=unsupported_provider,
            model_id="unsupported/model",
            prompt="forecast prompt",
            options={},
        )


def test_openai_provider_forwards_options_without_defaults():
    """Provider should forward only caller-supplied OpenAI options."""
    from utils.llm.providers.openai import OpenAIProvider

    with patch("utils.llm.providers.openai.OpenAI") as mock_openai:
        response = MagicMock(status="completed", output_text=" 42 ")
        mock_client = MagicMock()
        mock_client.responses.create.return_value = response
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(api_key="sk-test")
        text = provider._call_model(
            model_id="gpt-5-mini-2025-08-07",
            prompt="forecast",
            options={"reasoning": {"effort": "low"}, "tools": [{"type": "web_search"}]},
        )

    assert text == "42"
    mock_client.responses.create.assert_called_once_with(
        model="gpt-5-mini-2025-08-07",
        input="forecast",
        reasoning={"effort": "low"},
        tools=[{"type": "web_search"}],
    )


def test_openai_provider_does_not_retry_forbidden_responses():
    """A 403 such as a misalignment policy violation must fail without retrying."""
    import httpx
    from openai import PermissionDeniedError

    from utils.llm.providers.openai import OpenAIProvider

    forbidden = PermissionDeniedError(
        "misalignment_policy_violation",
        response=httpx.Response(403, request=httpx.Request("POST", "https://api.openai.com")),
        body={"code": "misalignment_policy_violation"},
    )

    with (
        patch("utils.llm.providers.openai.OpenAI") as mock_openai,
        patch("utils.llm.utils.time.sleep") as mock_sleep,
    ):
        mock_client = MagicMock()
        mock_client.responses.create.side_effect = forbidden
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(api_key="sk-test")
        with pytest.raises(PermissionDeniedError):
            provider.get_response(model_id="gpt-6-astra", prompt="forecast", options={})

    assert mock_client.responses.create.call_count == 1
    mock_sleep.assert_not_called()


def _openai_response(**fields: Any) -> MagicMock:
    """Return a Responses API response mock with no auto-created status fields."""
    return MagicMock(**{"incomplete_details": None, "error": None, "output_text": "", **fields})


@pytest.mark.parametrize(
    ("error_code", "error_message"),
    [
        ("server_error", "The server had an error"),
        ("rate_limit_exceeded", "Rate limit reached for the model"),
    ],
)
def test_openai_provider_treats_server_side_failure_as_transient(error_code, error_message):
    """A `failed` response caused by the provider's side must be retryable and keep its cause."""
    from utils.llm.providers.openai import OpenAIProvider
    from utils.llm.utils import TransientProviderError

    with patch("utils.llm.providers.openai.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_client.responses.create.return_value = _openai_response(
            status="failed",
            error=SimpleNamespace(code=error_code, message=error_message),
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(api_key="sk-test")
        with pytest.raises(TransientProviderError) as excinfo:
            provider._call_model(model_id="gpt-5.2", prompt="forecast", options={})

    message = str(excinfo.value)
    assert "gpt-5.2" in message
    assert "status=failed" in message
    assert error_code in message
    assert error_message in message


def test_openai_provider_does_not_retry_an_incomplete_response():
    """A response the model stopped early is terminal and names why it stopped."""
    from utils.llm.providers.openai import OpenAIProvider
    from utils.llm.utils import TransientProviderError

    with (
        patch("utils.llm.providers.openai.OpenAI") as mock_openai,
        patch("utils.llm.utils.time.sleep") as mock_sleep,
    ):
        mock_client = MagicMock()
        mock_client.responses.create.return_value = _openai_response(
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(api_key="sk-test")
        with pytest.raises(RuntimeError) as excinfo:
            provider.get_response(model_id="gpt-5.2", prompt="forecast", options={})

    assert not isinstance(excinfo.value, TransientProviderError)
    message = str(excinfo.value)
    assert "gpt-5.2" in message
    assert "status=incomplete" in message
    assert "max_output_tokens" in message
    assert mock_client.responses.create.call_count == 1
    mock_sleep.assert_not_called()


def test_openai_provider_reports_failed_response_with_terminal_error_code():
    """A `failed` response the request caused is terminal and names the error code."""
    from utils.llm.providers.openai import OpenAIProvider
    from utils.llm.utils import TransientProviderError

    with patch("utils.llm.providers.openai.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_client.responses.create.return_value = _openai_response(
            status="failed",
            error=SimpleNamespace(code="invalid_prompt", message="Prompt was rejected"),
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(api_key="sk-test")
        with pytest.raises(RuntimeError) as excinfo:
            provider._call_model(model_id="gpt-5.2", prompt="forecast", options={})

    assert not isinstance(excinfo.value, TransientProviderError)
    message = str(excinfo.value)
    assert "gpt-5.2" in message
    assert "status=failed" in message
    assert "invalid_prompt" in message
    assert "Prompt was rejected" in message


def test_openai_provider_route_fields_override_reserved_options():
    """Provider should keep OpenAI route-owned fields authoritative."""
    from utils.llm.providers.openai import OpenAIProvider

    with patch("utils.llm.providers.openai.OpenAI") as mock_openai:
        response = MagicMock(status="completed", output_text="forecast")
        mock_client = MagicMock()
        mock_client.responses.create.return_value = response
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(api_key="sk-test")
        provider._call_model(
            model_id="gpt-5-mini-2025-08-07",
            prompt="forecast",
            options={"model": "wrong-model", "input": "wrong-prompt", "temperature": 0},
        )

    mock_client.responses.create.assert_called_once_with(
        model="gpt-5-mini-2025-08-07",
        input="forecast",
        temperature=0,
    )


def _fake_anthropic_stream(*, text: str | None, stop_reason: str, content: list | None = None):
    final_message = MagicMock()
    final_message.stop_reason = stop_reason
    final_message.content = (
        content if content is not None else [SimpleNamespace(type="text", text=text or "")]
    )
    final_message.model_dump_json.return_value = "{}"
    stream = MagicMock()
    stream.__enter__.return_value = stream
    stream.get_final_message.return_value = final_message
    if text is None:
        stream.get_final_text.side_effect = RuntimeError(
            ".get_final_text() can only be called when the API returns a `text` content block."
        )
    else:
        stream.get_final_text.return_value = text
    return stream


def test_anthropic_provider_forwards_options_without_asserting_max_tokens():
    """Anthropic provider should forward caller options without default max tokens."""
    from utils.llm.providers.anthropic import AnthropicProvider

    stream = _fake_anthropic_stream(text="forecast", stop_reason="end_turn")

    with patch("anthropic.Anthropic") as mock_anthropic:
        mock_client = MagicMock()
        mock_client.messages.stream.return_value = stream
        mock_anthropic.return_value = mock_client

        provider = AnthropicProvider(api_key="sk-ant-test")
        text = provider._call_model(
            model_id="claude-opus-4-6",
            prompt="forecast",
            options={
                "max_tokens": 16000,
                "output_config": {"effort": "max"},
                "thinking": {"type": "adaptive"},
                "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            },
        )

    assert text == "forecast"
    mock_client.messages.stream.assert_called_once_with(
        model="claude-opus-4-6",
        messages=[{"role": "user", "content": "forecast"}],
        max_tokens=16000,
        output_config={"effort": "max"},
        thinking={"type": "adaptive"},
        tools=[{"type": "web_search_20250305", "name": "web_search"}],
    )


def test_anthropic_provider_route_fields_override_reserved_options():
    """Anthropic provider should keep route-owned fields authoritative."""
    from utils.llm.providers.anthropic import AnthropicProvider

    stream = _fake_anthropic_stream(text="forecast", stop_reason="end_turn")

    with patch("anthropic.Anthropic") as mock_anthropic:
        mock_client = MagicMock()
        mock_client.messages.stream.return_value = stream
        mock_anthropic.return_value = mock_client

        provider = AnthropicProvider(api_key="sk-ant-test")
        provider._call_model(
            model_id="claude-opus-4-6",
            prompt="forecast",
            options={
                "model": "wrong-model",
                "messages": [{"role": "user", "content": "wrong-prompt"}],
                "max_tokens": 16000,
            },
        )

    mock_client.messages.stream.assert_called_once_with(
        model="claude-opus-4-6",
        messages=[{"role": "user", "content": "forecast"}],
        max_tokens=16000,
    )


def test_anthropic_provider_uses_beta_messages_for_fallback_options():
    """Anthropic fallback options should route through the beta Messages API."""
    from utils.llm.providers.anthropic import AnthropicProvider

    stream = _fake_anthropic_stream(text="forecast", stop_reason="end_turn")

    with patch("anthropic.Anthropic") as mock_anthropic:
        mock_client = MagicMock()
        mock_client.beta.messages.stream.return_value = stream
        mock_anthropic.return_value = mock_client

        provider = AnthropicProvider(api_key="sk-ant-test")
        text = provider._call_model(
            model_id="claude-fable-5",
            prompt="forecast",
            options={
                "max_tokens": 16000,
                "fallbacks": [{"model": "claude-opus-4-8"}],
                "betas": ["server-side-fallback-2026-06-01"],
            },
        )

    assert text == "forecast"
    mock_client.beta.messages.stream.assert_called_once_with(
        model="claude-fable-5",
        messages=[{"role": "user", "content": "forecast"}],
        max_tokens=16000,
        fallbacks=[{"model": "claude-opus-4-8"}],
        betas=["server-side-fallback-2026-06-01"],
    )
    mock_client.messages.stream.assert_not_called()


def test_anthropic_provider_uses_sdk_final_text_helper():
    """Provider should use Anthropic SDK final-text extraction."""
    from utils.llm.providers.anthropic import AnthropicProvider

    stream = _fake_anthropic_stream(text="  *0.25\n*0.50  ", stop_reason="end_turn")

    with patch("anthropic.Anthropic") as mock_anthropic:
        mock_client = MagicMock()
        mock_client.messages.stream.return_value = stream
        mock_anthropic.return_value = mock_client

        provider = AnthropicProvider(api_key="sk-ant-test")
        text = provider._call_model(
            model_id="claude-opus-4-6",
            prompt="forecast",
            options={"max_tokens": 4096},
        )

    assert text == "*0.25\n*0.50"
    stream.get_final_text.assert_called_once_with()


def test_anthropic_provider_logs_raw_response_when_response_has_no_text(caplog):
    """Provider should log the raw provider response when text extraction fails."""
    from utils.llm.providers.anthropic import AnthropicProvider

    final_message = MagicMock()
    final_message.stop_reason = "end_turn"
    final_message.content = [
        SimpleNamespace(type="thinking", thinking="private reasoning"),
        SimpleNamespace(type="server_tool_use", name="web_search"),
    ]
    final_message.model_dump_json.return_value = '{"raw":"provider response"}'
    stream = MagicMock()
    stream.__enter__.return_value = stream
    stream.get_final_text.side_effect = RuntimeError(
        ".get_final_text() can only be called when the API returns a `text` content block."
    )
    stream.get_final_message.return_value = final_message

    caplog.set_level("ERROR", logger="utils.llm.providers.anthropic")
    with patch("anthropic.Anthropic") as mock_anthropic:
        mock_client = MagicMock()
        mock_client.messages.stream.return_value = stream
        mock_anthropic.return_value = mock_client

        provider = AnthropicProvider(api_key="sk-ant-test")
        with pytest.raises(RuntimeError, match="content block"):
            provider._call_model(
                model_id="claude-opus-4-6",
                prompt="forecast",
                options={"max_tokens": 4096},
            )

    assert "LLM provider response did not include text content" in caplog.text
    assert "response=" in caplog.text
    assert '{"raw":"provider response"}' in caplog.text


def test_anthropic_provider_continues_turn_after_pause_turn():
    """A paused server-tool turn is continued until it ends; all text is returned."""
    from utils.llm.providers.anthropic import AnthropicProvider

    paused_content = [
        SimpleNamespace(type="text", text="I'll research this first."),
        SimpleNamespace(type="server_tool_use", name="web_search"),
    ]
    paused = _fake_anthropic_stream(
        text="I'll research this first.", stop_reason="pause_turn", content=paused_content
    )
    finished = _fake_anthropic_stream(text="Answer: *0.04*", stop_reason="end_turn")

    with patch("anthropic.Anthropic") as mock_anthropic:
        mock_client = MagicMock()
        mock_client.messages.stream.side_effect = [paused, finished]
        mock_anthropic.return_value = mock_client

        provider = AnthropicProvider(api_key="sk-ant-test")
        text = provider._call_model(
            model_id="claude-fable-5-1",
            prompt="forecast",
            options={"max_tokens": 128000},
        )

    assert text == "I'll research this first.\nAnswer: *0.04*"
    assert mock_client.messages.stream.call_count == 2
    second_call = mock_client.messages.stream.call_args_list[1]
    assert second_call.kwargs["messages"] == [
        {"role": "user", "content": "forecast"},
        {"role": "assistant", "content": paused_content},
    ]
    assert second_call.kwargs["max_tokens"] == 128000


def test_anthropic_provider_returns_text_when_turn_ends_at_stop_sequence():
    """A turn that stops at a caller-supplied stop sequence is finished; its text is returned."""
    from utils.llm.providers.anthropic import AnthropicProvider

    stream = _fake_anthropic_stream(text="Answer: *0.04*", stop_reason="stop_sequence")

    with patch("anthropic.Anthropic") as mock_anthropic:
        mock_client = MagicMock()
        mock_client.messages.stream.return_value = stream
        mock_anthropic.return_value = mock_client

        provider = AnthropicProvider(api_key="sk-ant-test")
        text = provider._call_model(
            model_id="claude-fable-5-1",
            prompt="forecast",
            options={"max_tokens": 128000, "stop_sequences": ["\n\n"]},
        )

    assert text == "Answer: *0.04*"
    assert mock_client.messages.stream.call_count == 1


def test_anthropic_provider_continues_turn_when_paused_segment_has_no_text():
    """A pause before any text block is not a missing-text error; the turn is continued."""
    from utils.llm.providers.anthropic import AnthropicProvider

    paused = _fake_anthropic_stream(
        text=None,
        stop_reason="pause_turn",
        content=[SimpleNamespace(type="server_tool_use", name="web_search")],
    )
    finished = _fake_anthropic_stream(text="*0.04*", stop_reason="end_turn")

    with patch("anthropic.Anthropic") as mock_anthropic:
        mock_client = MagicMock()
        mock_client.messages.stream.side_effect = [paused, finished]
        mock_anthropic.return_value = mock_client

        provider = AnthropicProvider(api_key="sk-ant-test")
        text = provider._call_model(
            model_id="claude-fable-5-1", prompt="forecast", options={"max_tokens": 128000}
        )

    assert text == "*0.04*"


def test_anthropic_provider_stops_continuing_after_too_many_pauses():
    """A turn that never stops pausing raises instead of looping forever."""
    from utils.llm.providers import anthropic as anthropic_provider

    streams = [
        _fake_anthropic_stream(text="still working", stop_reason="pause_turn")
        for _ in range(anthropic_provider.MAX_PAUSE_TURN_CONTINUATIONS + 1)
    ]

    with patch("anthropic.Anthropic") as mock_anthropic:
        mock_client = MagicMock()
        mock_client.messages.stream.side_effect = streams
        mock_anthropic.return_value = mock_client

        provider = anthropic_provider.AnthropicProvider(api_key="sk-ant-test")
        with pytest.raises(RuntimeError, match="pause_turn"):
            provider._call_model(
                model_id="claude-fable-5-1", prompt="forecast", options={"max_tokens": 128000}
            )


@pytest.mark.parametrize(
    "stop_reason",
    ["max_tokens", "refusal", "model_context_window_exceeded", "tool_use"],
)
def test_anthropic_provider_raises_when_turn_ends_for_any_other_reason(stop_reason):
    """A stop that is neither finished nor paused raises, names the reason, and is not resumed."""
    from utils.llm.providers.anthropic import AnthropicProvider

    stream = _fake_anthropic_stream(text="partial answer so far", stop_reason=stop_reason)

    with patch("anthropic.Anthropic") as mock_anthropic:
        mock_client = MagicMock()
        mock_client.messages.stream.return_value = stream
        mock_anthropic.return_value = mock_client

        provider = AnthropicProvider(api_key="sk-ant-test")
        with pytest.raises(RuntimeError, match=stop_reason):
            provider._call_model(
                model_id="claude-fable-5-1", prompt="forecast", options={"max_tokens": 128000}
            )

    assert mock_client.messages.stream.call_count == 1


def test_anthropic_provider_does_not_retry_a_truncated_turn():
    """A max_tokens stop reaches the caller after one call; the retry loop must not re-run it."""
    from utils.llm.providers.anthropic import AnthropicProvider

    stream = _fake_anthropic_stream(text="partial", stop_reason="max_tokens")

    with patch("anthropic.Anthropic") as mock_anthropic:
        mock_client = MagicMock()
        mock_client.messages.stream.return_value = stream
        mock_anthropic.return_value = mock_client

        provider = AnthropicProvider(api_key="sk-ant-test", default_wait_time=1)
        with pytest.raises(RuntimeError, match="max_tokens"):
            provider.get_response(
                model_id="claude-fable-5-1", prompt="forecast", options={"max_tokens": 128000}
            )

    assert mock_client.messages.stream.call_count == 1


def test_google_provider_forwards_options_as_generate_content_config():
    """Google provider should treat options as GenerateContentConfig fields."""
    from utils.llm.providers.google import GoogleProvider

    with patch("utils.llm.providers.google.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value.text = "forecast"
        mock_client_cls.return_value = mock_client

        provider = GoogleProvider(api_key="google-test")
        text = provider._call_model(
            model_id="gemini-2.5-pro",
            prompt="forecast",
            options={"temperature": 0, "tools": [{"googleSearch": {}}]},
        )

    assert text == "forecast"
    mock_client.models.generate_content.assert_called_once()
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-2.5-pro"
    assert call_kwargs["contents"] == "forecast"
    assert call_kwargs["config"].model_dump(exclude_none=True) == {
        "temperature": 0.0,
        "tools": [{"google_search": {}}],
    }


def test_google_provider_route_fields_are_not_config_options():
    """Google provider should not let route-owned fields become config options."""
    from utils.llm.providers.google import GoogleProvider

    with patch("utils.llm.providers.google.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value.text = "forecast"
        mock_client_cls.return_value = mock_client

        provider = GoogleProvider(api_key="google-test")
        text = provider._call_model(
            model_id="gemini-2.5-pro",
            prompt="forecast",
            options={"model": "wrong", "contents": "wrong", "temperature": 0},
        )

    assert text == "forecast"
    mock_client.models.generate_content.assert_called_once()
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-2.5-pro"
    assert call_kwargs["contents"] == "forecast"
    assert call_kwargs["config"].model_dump(exclude_none=True) == {"temperature": 0.0}


def test_google_provider_rejects_response_without_text():
    """Google provider should not return None when the SDK response has no text."""
    from utils.llm.providers.google import GoogleProvider

    with patch("utils.llm.providers.google.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value.text = None
        mock_client_cls.return_value = mock_client

        provider = GoogleProvider(api_key="google-test")
        with pytest.raises(RuntimeError, match="Google response did not include text"):
            provider._call_model(
                model_id="gemini-2.5-pro",
                prompt="forecast",
                options={},
            )


def test_xai_provider_route_fields_override_reserved_options():
    """Provider should keep xAI route-owned fields authoritative."""
    from utils.llm.providers.xai import XAIProvider

    with patch("utils.llm.providers.xai.openai.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.status = "completed"
        mock_response.output_text = "forecast"
        mock_client.responses.create.return_value = mock_response
        mock_openai.return_value = mock_client

        provider = XAIProvider(api_key="xai-test")
        text = provider._call_model(
            model_id="grok-4-0709",
            prompt="forecast",
            options={
                "model": "wrong-model",
                "input": "wrong-prompt",
                "temperature": 0,
            },
        )

    assert text == "forecast"
    mock_client.responses.create.assert_called_once_with(
        model="grok-4-0709",
        input="forecast",
        temperature=0,
    )


def test_xai_provider_treats_server_side_failure_as_transient():
    """The xAI provider shares the OpenAI Responses status handling, so this is retryable."""
    from utils.llm.providers.xai import XAIProvider
    from utils.llm.utils import TransientProviderError

    with patch("utils.llm.providers.xai.openai.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_client.responses.create.return_value = _openai_response(
            status="failed",
            error=SimpleNamespace(code="server_error", message="upstream error"),
        )
        mock_openai.return_value = mock_client

        provider = XAIProvider(api_key="xai-test")
        with pytest.raises(TransientProviderError) as excinfo:
            provider._call_model(model_id="grok-4-0709", prompt="forecast", options={})

    message = str(excinfo.value)
    assert "grok-4-0709" in message
    assert "server_error" in message
    assert "upstream error" in message


def test_together_provider_route_fields_override_reserved_options():
    """Together provider should keep route-owned fields authoritative."""
    from utils.llm.providers.together import TogetherProvider

    with patch("utils.llm.providers.together.Together") as mock_together:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value.choices[0].message.content = "forecast"
        mock_together.return_value = mock_client

        provider = TogetherProvider(api_key="together-test")
        text = provider._call_model(
            model_id="deepseek-ai/DeepSeek-V3.1",
            prompt="forecast",
            options={
                "model": "wrong-model",
                "messages": [{"role": "user", "content": "wrong-prompt"}],
                "temperature": 0,
            },
        )

    assert text == "forecast"
    mock_client.chat.completions.create.assert_called_once_with(
        model="deepseek-ai/DeepSeek-V3.1",
        messages=[{"role": "user", "content": "forecast"}],
        temperature=0,
    )


def _openai_chat_stream_chunk(content, finish_reason=None):
    chunk = MagicMock()
    chunk.choices = [MagicMock(delta=MagicMock(content=content), finish_reason=finish_reason)]
    return chunk


def _openai_chat_usage_only_chunk():
    chunk = MagicMock()
    chunk.choices = []
    return chunk


def _openai_compatible_chat_provider_cases():
    from utils.llm.providers.deepseek import DeepSeekProvider
    from utils.llm.providers.moonshot_ai import MoonshotAIProvider
    from utils.llm.providers.zai import ZAIProvider

    return [
        pytest.param(
            MoonshotAIProvider,
            "kimi-k2.6",
            "https://api.moonshot.ai/v1",
            "Moonshot AI",
            id="moonshot_ai",
        ),
        pytest.param(ZAIProvider, "glm-5.3", "https://api.z.ai/api/paas/v4", "Z.ai", id="zai"),
        pytest.param(
            DeepSeekProvider,
            "deepseek-flash",
            "https://api.deepseek.com",
            "DeepSeek",
            id="deepseek",
        ),
    ]


@pytest.mark.parametrize(
    "provider_class, model_id, base_url, provider_name", _openai_compatible_chat_provider_cases()
)
def test_openai_compatible_chat_provider_streams_chat_completions_route(
    provider_class, model_id, base_url, provider_name
):
    """Chat-completions providers should stream through their OpenAI-compatible base URL."""
    tools = [{"type": "web_search", "web_search": {"enable": True}}]

    with patch("utils.llm.providers.openai_compatible_chat.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = [
            _openai_chat_stream_chunk(None),  # role-only opening chunk carries no text
            _openai_chat_stream_chunk(" fore"),
            _openai_chat_stream_chunk("cast "),
            _openai_chat_usage_only_chunk(),  # trailing usage chunk has no choices
        ]
        mock_openai.return_value = mock_client

        provider = provider_class(api_key="chat-test")
        text = provider._call_model(
            model_id=model_id,
            prompt="forecast",
            options={
                "model": "wrong-model",
                "messages": [{"role": "user", "content": "wrong-prompt"}],
                "reasoning_effort": "max",
                "tools": tools,
            },
        )

    assert text == "forecast"
    assert provider.retry_message == f"{provider_name} API request failed."
    mock_openai.assert_called_once_with(api_key="chat-test", base_url=base_url)
    mock_client.chat.completions.create.assert_called_once_with(
        model=model_id,
        messages=[{"role": "user", "content": "forecast"}],
        reasoning_effort="max",
        tools=tools,
        stream=True,
    )


@pytest.mark.parametrize(
    "provider_class, model_id, base_url, provider_name", _openai_compatible_chat_provider_cases()
)
def test_openai_compatible_chat_provider_rejects_stream_without_text(
    provider_class, model_id, base_url, provider_name
):
    """A stream that carries no text should raise an error naming the provider."""
    with patch("utils.llm.providers.openai_compatible_chat.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = [
            _openai_chat_stream_chunk(None),
            _openai_chat_stream_chunk("   "),
            _openai_chat_usage_only_chunk(),
        ]
        mock_openai.return_value = mock_client

        provider = provider_class(api_key="chat-test")
        with pytest.raises(RuntimeError, match=f"{provider_name} response did not include text"):
            provider._call_model(model_id=model_id, prompt="forecast", options={})


@pytest.mark.parametrize(
    "provider_class, model_id, base_url, provider_name", _openai_compatible_chat_provider_cases()
)
@pytest.mark.parametrize("final_finish_reason", ["stop", None])
def test_openai_compatible_chat_provider_returns_text_when_stream_finishes_normally(
    provider_class, model_id, base_url, provider_name, final_finish_reason
):
    """A stream that ends with `stop`, or reports no reason at all, returns its text."""
    with patch("utils.llm.providers.openai_compatible_chat.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = [
            _openai_chat_stream_chunk("0.42"),
            _openai_chat_stream_chunk(None, finish_reason=final_finish_reason),
            _openai_chat_usage_only_chunk(),
        ]
        mock_openai.return_value = mock_client

        provider = provider_class(api_key="chat-test")
        text = provider._call_model(model_id=model_id, prompt="forecast", options={})

    assert text == "0.42"


@pytest.mark.parametrize(
    "provider_class, model_id, base_url, provider_name", _openai_compatible_chat_provider_cases()
)
@pytest.mark.parametrize(
    "finish_reason",
    [
        "length",
        "sensitive",
        "model_context_window_exceeded",
        "tool_calls",
        "network_error",
        "content_filter",
        "insufficient_system_resource",
        "aborted",
    ],
)
def test_openai_compatible_chat_provider_rejects_stream_that_stops_early(
    provider_class, model_id, base_url, provider_name, finish_reason
):
    """A stream whose final reason is not `stop` raises naming the reason, not partial text."""
    with patch("utils.llm.providers.openai_compatible_chat.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = [
            _openai_chat_stream_chunk("partial reasoning, no answer yet"),
            _openai_chat_stream_chunk(None, finish_reason=finish_reason),
        ]
        mock_openai.return_value = mock_client

        provider = provider_class(api_key="chat-test")
        with pytest.raises(RuntimeError, match=rf"{provider_name}.*{model_id}.*{finish_reason}"):
            provider._call_model(model_id=model_id, prompt="forecast", options={})


@pytest.mark.parametrize(
    "provider_class, model_id, base_url, provider_name", _openai_compatible_chat_provider_cases()
)
@pytest.mark.parametrize(
    "finish_reason, transient",
    [
        ("network_error", True),
        ("insufficient_system_resource", True),
        ("length", False),
        ("sensitive", False),
        ("model_context_window_exceeded", False),
        ("tool_calls", False),
        ("content_filter", False),
        ("aborted", False),
    ],
)
def test_openai_compatible_chat_provider_retries_only_a_provider_side_stop(
    provider_class, model_id, base_url, provider_name, finish_reason, transient
):
    """Only a provider-side stop is worth retrying; a truncated or refused answer is not."""
    from utils.llm.utils import is_transient

    with patch("utils.llm.providers.openai_compatible_chat.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = [
            _openai_chat_stream_chunk("partial"),
            _openai_chat_stream_chunk(None, finish_reason=finish_reason),
        ]
        mock_openai.return_value = mock_client

        provider = provider_class(api_key="chat-test")
        with pytest.raises(RuntimeError) as excinfo:
            provider._call_model(model_id=model_id, prompt="forecast", options={})

    assert is_transient(excinfo.value) is transient


def test_meta_provider_uses_openai_responses_route():
    """Meta provider should call the Meta Model API through the OpenAI Responses route."""
    from utils.llm.providers.meta import MetaProvider

    with patch("utils.llm.providers.meta.OpenAI") as mock_openai:
        response = MagicMock(status="completed", output_text=" 42 ")
        mock_client = MagicMock()
        mock_client.responses.create.return_value = response
        mock_openai.return_value = mock_client

        provider = MetaProvider(api_key="meta-test")
        text = provider._call_model(
            model_id="muse-spark-1.3",
            prompt="forecast",
            options={"reasoning": {"effort": "xhigh"}, "tools": [{"type": "web_search"}]},
        )

    assert text == "42"
    mock_openai.assert_called_once_with(api_key="meta-test", base_url="https://api.meta.ai/v1")
    mock_client.responses.create.assert_called_once_with(
        model="muse-spark-1.3",
        input="forecast",
        reasoning={"effort": "xhigh"},
        tools=[{"type": "web_search"}],
    )
    mock_client.chat.completions.create.assert_not_called()


def test_retry_helper_does_not_return_prompt_rewrite_sentinel():
    """Retry helper should raise provider errors instead of returning sentinels."""
    from utils.llm.utils import get_response_with_retry

    def failing_call() -> str:
        raise RuntimeError("repetitive patterns")

    with pytest.raises(RuntimeError, match="repetitive patterns"):
        get_response_with_retry(
            api_call=failing_call,
            wait_time=0,
            error_msg="provider failed",
            max_retries=1,
        )
