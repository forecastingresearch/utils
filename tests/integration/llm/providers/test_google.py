"""Integration tests for Google Gemini model helpers."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
import pytest
from google import genai
from google.genai import types

from tests.integration.helpers import assert_capital_of_france  # type: ignore[import]
from utils.llm.model_registry import (  # type: ignore[import]
    MODELS,
    Model,
    _get_provider_instance,
)
from utils.llm.model_runs import ACTIVE_MODEL_RUNS  # type: ignore[import]
from utils.llm.providers.google import GoogleProvider  # type: ignore[import]
from utils.llm.traces import Attempt  # type: ignore[import]

# Response fields the pinned google-genai is known to drop. `service_tier` is kept by 3.12.0.
KNOWN_DROPPED_FIELDS = {"usage_metadata.service_tier"}

GOOGLE_MODEL: Model | None = next(
    (model for model in MODELS if model.model_key == "gemini-3.8-flash"), None
)
assert GOOGLE_MODEL is not None


@pytest.mark.integration
def test_google_provider_get_response_live_call():
    """It invokes the live Google Gemini API and returns text."""
    assert_capital_of_france(
        lambda prompt: GOOGLE_MODEL.get_response(
            prompt,
            options={"temperature": 0},
        )
    )


def _field_paths(value: Any, prefix: str = "") -> set[str]:
    """Return the path of every field in a JSON value, in the SDK's snake_case naming."""
    if isinstance(value, list):
        return set().union(*(_field_paths(item, prefix) for item in value))
    if not isinstance(value, dict):
        return set()
    paths = set()
    for key, child in value.items():
        path = f"{prefix}{re.sub(r'(?<!^)(?=[A-Z])', '_', key).lower()}"
        paths |= {path} | _field_paths(child, f"{path}.")
    return paths


@pytest.mark.integration
def test_google_sdk_drops_no_new_response_fields():
    """Every field Gemini sends should reach the payload, apart from the known dropped ones.

    A failure means Google added response fields that the pinned google-genai does not know, so
    they are missing from payloads until the SDK is upgraded.
    """
    run = max(
        (
            run
            for run in ACTIVE_MODEL_RUNS
            if run.provider.name == "Google" and "googleSearch" in json.dumps(run.options)
        ),
        key=lambda run: run.release_date,
    )
    options = {**run.options, "should_return_http_response": True}
    options["thinking_config"] = {**options.get("thinking_config", {}), "include_thoughts": True}
    client = _get_provider_instance(GoogleProvider)._google_ai_client
    response = client.models.generate_content(
        model=run.provider_model_id,
        contents="Search the web: what is the latest population estimate for Comoros?",
        config=types.GenerateContentConfig(**options),
    )
    sent = json.loads(response.sdk_http_response.body)

    replay = httpx.MockTransport(lambda request: httpx.Response(200, json=sent))
    provider = GoogleProvider(api_key="replay")
    provider._google_ai_client = genai.Client(
        api_key="replay",
        http_options=types.HttpOptions(httpx_client=httpx.Client(transport=replay)),
    )
    attempt = Attempt()
    provider._call_model(
        model_id=run.provider_model_id, prompt="replay", options={}, attempt=attempt
    )

    dropped = _field_paths(sent) - _field_paths(attempt.payloads[0])
    assert dropped <= KNOWN_DROPPED_FIELDS, "google-genai drops new response fields; upgrade it"
