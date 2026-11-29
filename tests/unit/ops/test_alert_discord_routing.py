"""Discord-primary + Gmail P0-only routing tests for k-stock-engine."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest

from src.core.time import KRX_TZ
from src.ops import alerts, host_alert_contract
from src.ops.alert_policy import IncidentKind, build_page, build_resolved

DAY = date(2026, 11, 29)
T0 = datetime(2026, 11, 29, 8, 45, tzinfo=KRX_TZ)


def test_kse_discord_router_splits_p0_p1_p2_p3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sender = alerts.sender_from_env(
        {
            "ALERT_DISCORD_WEBHOOK_CRITICAL": "https://discord.com/api/webhooks/1/crit",
            "ALERT_DISCORD_WEBHOOK_OPS": "https://discord.com/api/webhooks/2/ops",
            "ALERT_DISCORD_WEBHOOK_API": "https://discord.com/api/webhooks/3/api",
            "ALERT_GMAIL_USER": "bot@gmail.com",
            "ALERT_GMAIL_APP_PASSWORD": "pw",
            "ALERT_GMAIL_TO": "ops@gmail.com",
        }
    )
    assert isinstance(sender, alerts.DiscordRouterSender)

    discord_calls: list[tuple[str, dict[str, Any]]] = []
    gmail_subjects: list[str] = []

    monkeypatch.setattr(
        host_alert_contract,
        "send_discord_webhook",
        lambda url, payload, **_kw: (
            discord_calls.append((url, payload)) or host_alert_contract.ChannelResult("discord", True, True, 204)
        ),
    )
    monkeypatch.setattr(
        host_alert_contract,
        "send_gmail",
        lambda _c, subj, _b, **_kw: (
            gmail_subjects.append(subj) or host_alert_contract.ChannelResult("gmail", True, True)
        ),
    )

    # P0: NO_SEAL -> Discord #critical + Gmail
    alerts.dispatch(build_page(IncidentKind.NO_SEAL, DAY), sender=sender, alerts_dir=tmp_path, now=T0)
    assert discord_calls[-1][0].endswith("/1/crit")
    assert "🚨 [비상 · KSE]" in discord_calls[-1][1]["embeds"][0]["title"]
    assert len(gmail_subjects) == 1

    # P1: PRESEAL_BLOCKED -> Discord #critical ONLY (no Gmail)
    alerts.dispatch(build_page(IncidentKind.PRESEAL_BLOCKED, DAY), sender=sender, alerts_dir=tmp_path, now=T0)
    assert discord_calls[-1][0].endswith("/1/crit")
    assert len(gmail_subjects) == 1

    # P2: BACKUP_STALE & resolved -> Discord #ops ONLY (no Gmail)
    alerts.dispatch(build_page(IncidentKind.BACKUP_STALE, DAY), sender=sender, alerts_dir=tmp_path, now=T0)
    assert discord_calls[-1][0].endswith("/2/ops")
    alerts.dispatch(build_resolved(IncidentKind.NO_SEAL, DAY), sender=sender, alerts_dir=tmp_path, now=T0)
    assert discord_calls[-1][0].endswith("/2/ops")
    assert "✅ [해결 · KSE]" in discord_calls[-1][1]["embeds"][0]["title"]
    assert len(gmail_subjects) == 1

    # P3: CREDENTIAL_EXPIRY -> Discord #api ONLY (no Gmail)
    alerts.dispatch(build_page(IncidentKind.CREDENTIAL_EXPIRY, DAY), sender=sender, alerts_dir=tmp_path, now=T0)
    assert discord_calls[-1][0].endswith("/3/api")
    assert "🔑 [API · KSE]" in discord_calls[-1][1]["embeds"][0]["title"]
    assert len(gmail_subjects) == 1
