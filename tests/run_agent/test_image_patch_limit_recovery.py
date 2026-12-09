"""Recover OpenAI patch-limit failures without discarding image attachments."""
import base64
import io
import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai import APIError, BadRequestError
from PIL import Image

from agent.conversation_loop import _image_error_max_dimension
from agent.error_classifier import FailoverReason, classify_api_error

ERROR = (
    "The image you provided requires 61348 patches after processing, "
    "exceeding the limit of 30000. Please resize the image and try again."
)


def _error(status=None, message=ERROR):
    request = httpx.Request("POST", "https://example.invalid/responses")
    body = {"message": message}
    if status:
        return BadRequestError(message, response=httpx.Response(status, request=request), body=body)
    return APIError(message, request=request, body=body)


@pytest.mark.parametrize("status", [None, 400])
def test_patch_error_recovers_as_image_size_not_context_or_provider_failure(status):
    classified = classify_api_error(_error(status), provider="openai-codex", model="gpt-6.1-sol")
    assert classified.reason is FailoverReason.image_too_large
    assert classified.retryable
    assert not classified.should_compress
    assert not classified.should_rotate_credential


@pytest.mark.parametrize("limit", [30000, 10000, 6144, 2500, 1])
def test_reported_patch_budget_bounds_rounded_patch_count(limit):
    error = _error(message=ERROR.replace("30000", f"{limit:,}"))
    dimension = _image_error_max_dimension(error)
    assert dimension > 0
    assert math.ceil(dimension / 32) ** 2 <= limit


def test_unrelated_patch_errors_do_not_set_an_image_dimension():
    assert _image_error_max_dimension(Exception("Build requires 61348 patches after processing, exceeding the limit of 30000")) is None
    assert _image_error_max_dimension(_error(message=ERROR.replace("30000", "0"))) is None


@pytest.fixture(scope="module")
def oversized_url():
    # Same geometry as the actual rejected map, but tiny on disk: verifies
    # pixel recovery even when byte-size checks alone would accept the PNG.
    buf = io.BytesIO()
    with Image.new("L", (10000, 6250), color=100) as img:
        img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _dimensions(url):
    with Image.open(io.BytesIO(base64.b64decode(url.partition(",")[2]))) as img:
        return img.size


@pytest.mark.parametrize("shape", ["image_url", "input_image"])
def test_real_shrinker_fits_reported_patch_limit_and_preserves_text(oversized_url, shape):
    from agent.conversation_compression import try_shrink_image_parts_in_messages
    ref = {"url": oversized_url} if shape == "image_url" else oversized_url
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "Inspect the road-trip map"},
        {"type": shape, "image_url": ref},
    ]}]
    assert len(oversized_url) < 4 * 1024 * 1024
    assert try_shrink_image_parts_in_messages(messages, max_dimension=_image_error_max_dimension(_error()))
    image = messages[0]["content"][1]["image_url"]
    url = image["url"] if isinstance(image, dict) else image
    w, h = _dimensions(url)
    assert math.ceil(w / 32) * math.ceil(h / 32) <= 30000
    assert w / h == pytest.approx(10000 / 6250)
    assert messages[0]["content"][0]["text"] == "Inspect the road-trip map"
    assert not try_shrink_image_parts_in_messages(messages, max_dimension=_image_error_max_dimension(_error()))


def test_real_codex_turn_shrinks_then_retries_successfully(oversized_url):
    from run_agent import AIAgent
    with (
        patch("run_agent.get_tool_definitions", return_value=[]),
        patch("run_agent.check_toolset_requirements", return_value={}),
        patch("run_agent.OpenAI"),
    ):
        agent = AIAgent(api_key="test-key", base_url="https://example.invalid/v1", model="gpt-6.1-sol", quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent.api_mode = "codex_responses"
    agent.provider = "openai-codex"
    agent.base_url = "https://chatgpt.com/backend-api/codex"
    agent._base_url_lower = agent.base_url.lower()
    agent._base_url_hostname = "chatgpt.com"
    agent._cached_system_prompt = "Describe the attached image."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent.tool_delay = 0
    agent._fallback_chain = []
    sent_sizes = []

    def respond(*args, **kwargs):
        payload = next(value for value in (*args, *kwargs.values()) if isinstance(value, dict) and "input" in value)
        images = [part for item in payload["input"] for part in item.get("content", []) if isinstance(part, dict) and part.get("type") == "input_image"]
        assert len(images) == 1  # Recovery must retain pixels, not strip them.
        sent_sizes.append(_dimensions(images[0]["image_url"]))
        w, h = sent_sizes[-1]
        if math.ceil(w / 32) * math.ceil(h / 32) > 30000:
            raise _error()
        return SimpleNamespace(status="completed", incomplete_details=None, output=[SimpleNamespace(type="message", status="completed", content=[SimpleNamespace(type="output_text", text="The map is readable.")])], output_text="The map is readable.", model=agent.model, usage=None)

    with (
        patch.object(agent, "_create_request_openai_client", return_value=MagicMock()),
        patch.object(agent, "_close_request_openai_client"),
        patch.object(agent, "_run_codex_stream", side_effect=respond),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation([
            {"type": "text", "text": "Describe this map"},
            {"type": "image_url", "image_url": {"url": oversized_url}},
        ])
    assert result["completed"] is True
    assert result["final_response"] == "The map is readable."
    assert len(sent_sizes) == 2
    assert sent_sizes[0] == (10000, 6250)
    assert sent_sizes[1][0] < sent_sizes[0][0]
