"""Regression tests for Demi's Slack gateway env template."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "deploy" / "demi" / "demi-hermes-gateway.env.example"
OPS_CHANNEL = "C0AS2DMUEVB"
ADMIN_CHANNEL = "C08QPPFGR16"
CHASE_USER = "U02BA6YDWMR"
BRANDON_USER = "U0351EQC49G"


def _read_env_template() -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in TEMPLATE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        assert sep, f"env line must use KEY=value form: {raw_line!r}"
        values[key] = value
    return values


def _csv(value: str) -> set[str]:
    return {part.strip() for part in value.split(",") if part.strip()}


def test_demi_admin_cron_channel_is_allowed_but_not_free_response():
    values = _read_env_template()

    assert values["SLACK_REQUIRE_MENTION"] == "true"
    assert _csv(values["SLACK_ALLOWED_CHANNELS"]) == {OPS_CHANNEL, ADMIN_CHANNEL}
    assert _csv(values["SLACK_FREE_RESPONSE_CHANNELS"]) == {OPS_CHANNEL}


def test_demi_brandon_is_authorized_in_template():
    values = _read_env_template()

    assert _csv(values["SLACK_ALLOWED_USERS"]) == {CHASE_USER, BRANDON_USER}


def test_demi_slack_env_template_does_not_contain_secrets():
    values = _read_env_template()
    joined_values = "\n".join(values.values()).lower()

    assert "xox" not in joined_values
    assert "token=" not in joined_values
    assert "secret" not in joined_values
