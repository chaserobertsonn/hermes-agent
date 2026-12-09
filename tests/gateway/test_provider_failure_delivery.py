"""Terminal provider failures belong to final delivery, once per chat turn."""

import pytest

from gateway.run import (
    _prepare_gateway_status_message,
    _sanitize_gateway_final_response,
)


@pytest.mark.parametrize("platform", ["slack", "telegram", "discord", "irc"])
@pytest.mark.parametrize(
    "status, final",
    [
        (
            "❌ API failed after 3 retries — RuntimeError: image has too many patches",
            "API call failed after 3 retries: RuntimeError: image has too many patches",
        ),
        (
            "❌ Rate limited after 3 retries — HTTP 429: rate limit exceeded",
            "API call failed after 3 retries: HTTP 429: rate limit exceeded",
        ),
        (
            "❌ Non-retryable error (HTTP 401): invalid API key",
            "Non-retryable error (HTTP 401): invalid API key",
        ),
    ],
)
def test_turn_delivers_provider_failure_once(platform, status, final):
    delivered = []
    prepared = _prepare_gateway_status_message(
        platform, "lifecycle", status, defer_provider_errors=True,
    )
    if prepared is not None:
        delivered.append(prepared)
    delivered.append(_sanitize_gateway_final_response(platform, final))

    assert len(delivered) == 1
    assert "provider" in delivered[0].lower()
    assert "HTTP" not in delivered[0]
    assert "RuntimeError" not in delivered[0]



@pytest.mark.parametrize("platform", ["local", "api_server", "webhook", "msgraph_webhook"])
def test_raw_surfaces_keep_provider_status(platform):
    status = "❌ API failed after 3 retries — HTTP 503: temporarily unavailable"
    assert _prepare_gateway_status_message(
        platform, "lifecycle", status, defer_provider_errors=True,
    ) == status


def test_nonterminal_warning_still_reaches_chat():
    status = "Non-retryable error: optional operation failed"
    prepared = _prepare_gateway_status_message(
        "slack", "warn", status, defer_provider_errors=True,
    )
    assert prepared is not None
    assert "provider" in prepared.lower()


def test_normal_lifecycle_status_still_reaches_chat():
    status = "Switched to fallback model."
    assert _prepare_gateway_status_message(
        "slack", "lifecycle", status, defer_provider_errors=True,
    ) == status
