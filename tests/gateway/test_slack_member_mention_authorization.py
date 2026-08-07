"""Slack channel-member-on-mention authorization regressions."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.slack import SlackAdapter
from gateway.run import GatewayRunner


ADMIN = "C_ADMIN"
OPS = "C_OPS"
OTHER = "C_OTHER"
BOT = "U_BOT"
MEMBER = "U_MEMBER"


def _runner(allowlisted: bool = False):
    runner = object.__new__(GatewayRunner)
    runner._is_user_authorized = lambda _source: allowlisted
    return runner


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.delenv("SLACK_MEMBER_MENTION_CHANNELS", raising=False)
    config = PlatformConfig(
        enabled=True,
        token="test",
        extra={
            "allowed_channels": [ADMIN, OPS],
            "free_response_channels": [OPS],
            "member_mention_channels": [ADMIN],
        },
    )
    value = SlackAdapter(config)
    value._app = MagicMock()
    value._app.client = AsyncMock()
    value._bot_user_id = BOT
    value._team_bot_user_ids = {"T_TEAM": BOT}
    value._channel_team = {ADMIN: "T_TEAM", OPS: "T_TEAM"}
    value._team_clients = {"T_TEAM": value._app.client}
    value._resolve_user_name = AsyncMock(return_value="Human Member")
    value._fetch_thread_context = AsyncMock(return_value="")
    value._fetch_thread_parent_text = AsyncMock(return_value="")
    value._reactions_enabled = lambda: False
    return value


def _event(*, text, channel=ADMIN, ts="100.000", thread_ts=None):
    event = {
        "text": text,
        "user": MEMBER,
        "channel": channel,
        "ts": ts,
        "channel_type": "channel",
        "team": "T_TEAM",
    }
    if thread_ts:
        event["thread_ts"] = thread_ts
    return event


def _install_gateway_gate(adapter, *, allowlisted=False):
    accepted = []
    runner = _runner(allowlisted=allowlisted)

    async def gate(event):
        if runner._is_event_user_authorized(event):
            accepted.append(event)

    adapter.handle_message = gate
    return accepted


@pytest.mark.asyncio
async def test_admin_member_explicit_mention_is_authorized(adapter):
    adapter._app.client.conversations_members.return_value = {
        "ok": True,
        "members": [MEMBER, BOT],
        "response_metadata": {},
    }
    accepted = _install_gateway_gate(adapter)

    await adapter._handle_slack_message(_event(text=f"<@{BOT}> help"))

    assert len(accepted) == 1
    assert accepted[0].text == "help"
    assert accepted[0].raw_message["_hermes_slack_member_mention_authorized"] is True


@pytest.mark.asyncio
async def test_admin_member_thread_followup_after_prior_mention_is_authorized(adapter):
    adapter._app.client.conversations_members.return_value = {
        "ok": True,
        "members": [MEMBER, BOT],
        "response_metadata": {},
    }
    adapter._app.client.conversations_replies.return_value = {
        "ok": True,
        "messages": [
            {"ts": "100.000", "user": MEMBER, "text": f"<@{BOT}> help"},
            {"ts": "100.100", "user": MEMBER, "text": "one more thing"},
        ],
        "response_metadata": {},
    }
    accepted = _install_gateway_gate(adapter)

    await adapter._handle_slack_message(
        _event(text="one more thing", ts="100.100", thread_ts="100.000")
    )

    assert len(accepted) == 1
    assert accepted[0].text == "one more thing"


@pytest.mark.asyncio
async def test_admin_unmentioned_top_level_message_is_rejected(adapter):
    accepted = _install_gateway_gate(adapter)

    await adapter._handle_slack_message(_event(text="ambient admin chatter"))

    assert accepted == []
    adapter._app.client.conversations_members.assert_not_awaited()


@pytest.mark.asyncio
async def test_admin_nonmember_explicit_mention_is_rejected(adapter):
    adapter._app.client.conversations_members.return_value = {
        "ok": True,
        "members": [BOT],
        "response_metadata": {},
    }
    accepted = _install_gateway_gate(adapter)

    await adapter._handle_slack_message(_event(text=f"<@{BOT}> help"))

    assert accepted == []


@pytest.mark.asyncio
async def test_other_channel_member_mention_policy_does_not_authorize(adapter):
    adapter.config.extra["allowed_channels"].append(OTHER)
    accepted = _install_gateway_gate(adapter)

    await adapter._handle_slack_message(
        _event(text=f"<@{BOT}> help", channel=OTHER)
    )

    assert accepted == []
    adapter._app.client.conversations_members.assert_not_awaited()


@pytest.mark.asyncio
async def test_existing_allowlisted_user_behavior_is_preserved_elsewhere(adapter):
    adapter.config.extra["allowed_channels"].append(OTHER)
    accepted = _install_gateway_gate(adapter, allowlisted=True)

    await adapter._handle_slack_message(
        _event(text=f"<@{BOT}> help", channel=OTHER)
    )

    assert len(accepted) == 1


@pytest.mark.asyncio
async def test_membership_lookup_error_fails_closed(adapter):
    adapter._app.client.conversations_members.return_value = {
        "ok": False,
        "error": "missing_scope",
    }
    accepted = _install_gateway_gate(adapter)

    await adapter._handle_slack_message(_event(text=f"<@{BOT}> help"))

    assert accepted == []
