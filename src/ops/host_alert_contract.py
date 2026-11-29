"""Canonical host alert contract shared across QuantOps projects (stdlib-only).

Provides 4-tier severity routing (P0..P3), Candidate B human-readable Korean Discord
Embed and Gmail plain-text formatting, secret redaction, Discord Webhook HTTP delivery
with HTTP 429 Retry-After parsing, and Gmail SMTP delivery without central SPOF.
"""

from __future__ import annotations

import http.client
import json
import re
import smtplib
import urllib.error
import urllib.parse
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from email.message import EmailMessage
from enum import StrEnum
from typing import Any, Final
from zoneinfo import ZoneInfo

CONTRACT_VERSION: Final[str] = "1.0.0"

_KST: Final[ZoneInfo] = ZoneInfo("Asia/Seoul")
_MASK: Final[str] = "***"
_USER_AGENT: Final[str] = "QuantOps-Alert/1.0"
_ALLOWED_DISCORD_PREFIXES: Final[tuple[str, ...]] = (
    "https://discord.com/api/webhooks/",
    "https://discordapp.com/api/webhooks/",
)
_DISCORD_WEBHOOK_RE: Final[re.Pattern[str]] = re.compile(
    r"https://discord(?:app)?\.com/api/webhooks/[^\s\"'`,;}\]]+",
    re.IGNORECASE,
)
_BEARER_RE: Final[re.Pattern[str]] = re.compile(r"(Bearer\s+)[^\s\"'`,;}\]]+", re.IGNORECASE)
_CRED_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?P<prefix>(?<![\w.\-])["']?[\w.\-]*(?:key|secret|password|token)["']?[ \t]*(?:=>|:|=)[ \t]*)"""
    r"""(?P<value>"(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*'|[^\s"'`,;}\]]+)""",
    re.IGNORECASE,
)

_MAX_EMBED_TITLE: Final[int] = 256
_MAX_EMBED_DESCRIPTION: Final[int] = 4000
_MAX_EMBED_FIELD: Final[int] = 1024
_MAX_CAUSE_HINT: Final[int] = 300
_MAX_GMAIL_SUBJECT: Final[int] = 140
_MAX_GMAIL_BODY: Final[int] = 4000

_COLOR_P0: Final[int] = 0xFF5555
_COLOR_P1: Final[int] = 0xE67E22
_COLOR_P2: Final[int] = 0xE5B567
_COLOR_P3: Final[int] = 0x6CB6FF
_COLOR_RESOLVED: Final[int] = 0x4CC38A


class AlertTier(StrEnum):
    """Four-tier routing classification shared across all QuantOps projects."""

    P0_EMERGENCY = "P0"
    P1_CRITICAL = "P1"
    P2_OPS = "P2"
    P3_API = "P3"


class DiscordRoute(StrEnum):
    """Target Discord webhook channel."""

    CRITICAL = "critical"
    OPS = "ops"
    API = "api"


P0_INCIDENT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "kca:order_entry",
        "kca:order_exit",
        "kca:order_reconcile_entry",
        "kca:order_reconcile_exit",
        "crypto:cycle_degraded",
        "crypto:paper_delisted_unresolved",
        "crypto:ledger_reconcile_mismatch",
        "crypto:order_journal_regressed",
        "crypto:daemon_crashed",
        "crypto:daemon_container_down",
        "crypto:daemon_unresponsive",
        "crypto:halt_streak",
        "crypto:recorder_unhealthy",
        "krx:regular_feed_down",
        "krx:stream_auth_rejected",
        "krx:journal_write_fail",
        "krx:daemon_crash_loop",
        "kse:no_seal",
    }
)


def classify_tier(
    project: str,
    kind: str,
    *,
    resolved: bool = False,
    api_notice: bool = False,
    ops_only: bool = False,
) -> AlertTier:
    """Deterministically map a project incident kind to one of the four alert tiers."""
    if resolved:
        return AlertTier.P2_OPS
    if api_notice:
        return AlertTier.P3_API
    if ops_only:
        return AlertTier.P2_OPS
    key = f"{project.strip().lower()}:{kind.strip().lower()}"
    if key in P0_INCIDENT_KEYS:
        return AlertTier.P0_EMERGENCY
    return AlertTier.P1_CRITICAL


def discord_route_for_tier(tier: AlertTier) -> DiscordRoute:
    """Map an AlertTier to its target Discord channel route."""
    if tier in (AlertTier.P0_EMERGENCY, AlertTier.P1_CRITICAL):
        return DiscordRoute.CRITICAL
    if tier is AlertTier.P3_API:
        return DiscordRoute.API
    return DiscordRoute.OPS


@dataclass(frozen=True, slots=True)
class AlertCard:
    """Human-readable Candidate B alert content."""

    project: str
    summary: str
    tier: AlertTier
    situation: str
    auto_action: str
    operator_action: str
    cause_hint: str = ""
    occurred_at: datetime | None = None
    resolved: bool = False


@dataclass(frozen=True, slots=True)
class DiscordConfig:
    """Per-route Discord webhook URLs (bearer secrets)."""

    critical_url: str = field(default="", repr=False)
    ops_url: str = field(default="", repr=False)
    api_url: str = field(default="", repr=False)

    def url_for(self, route: DiscordRoute) -> str:
        """Return the configured webhook URL for ``route``."""
        if route is DiscordRoute.CRITICAL:
            return self.critical_url
        if route is DiscordRoute.API:
            return self.api_url
        return self.ops_url


@dataclass(frozen=True, slots=True)
class GmailConfig:
    """Gmail SMTP configuration for P0 emergency and P1 fallback delivery."""

    user: str = field(default="", repr=False)
    app_password: str = field(default="", repr=False)
    to_addr: str = field(default="", repr=False)
    host: str = "smtp.gmail.com"
    port: int = 465
    use_starttls: bool = False

    @property
    def is_configured(self) -> bool:
        """Return True when all required Gmail SMTP credentials are non-blank."""
        return bool(self.user.strip() and self.app_password.strip() and self.to_addr.strip())


@dataclass(frozen=True, slots=True)
class ChannelResult:
    """Outcome of a single channel delivery attempt."""

    channel: str
    attempted: bool
    ok: bool
    http_status: int | None = None
    error_code: str | None = None
    retryable: bool = False
    retry_after_s: float | None = None


@dataclass(frozen=True, slots=True)
class DispatchResult:
    """Combined outcome of routing an AlertCard across Discord and Gmail."""

    tier: AlertTier
    discord_route: DiscordRoute
    discord: ChannelResult
    gmail: ChannelResult
    gmail_fallback_used: bool = False

    @property
    def any_delivered(self) -> bool:
        """Return True if at least one channel succeeded."""
        return self.discord.ok or self.gmail.ok


def redact_secrets(text: str, extra_secrets: Collection[str] = ()) -> str:
    """Mask explicit secrets, Discord webhook URLs, Bearer tokens, and credential pairs."""
    result = text
    candidates = sorted(
        {value for value in extra_secrets if isinstance(value, str) and len(value) >= 6},
        key=len,
        reverse=True,
    )
    for secret in candidates:
        result = result.replace(secret, _MASK)
    result = _DISCORD_WEBHOOK_RE.sub("https://discord.com/api/webhooks/***/***", result)
    result = _BEARER_RE.sub(r"\1" + _MASK, result)

    def _mask_pair(match: re.Match[str]) -> str:
        value = match.group("value")
        quote = value[0] if value and value[0] in "\"'" else ""
        return f"{match.group('prefix')}{quote}{_MASK}{quote}"

    return _CRED_RE.sub(_mask_pair, result)


def is_valid_discord_webhook_url(url: str) -> bool:
    """Validate that ``url`` is an HTTPS Discord webhook URL with id and token segments."""
    stripped = url.strip()
    for prefix in _ALLOWED_DISCORD_PREFIXES:
        if stripped.startswith(prefix):
            tail = stripped[len(prefix) :].split("?", 1)[0].strip("/")
            parts = [part for part in tail.split("/") if part]
            return len(parts) >= 2
    return False


def _kst_clock(occurred_at: datetime | None) -> str:
    if occurred_at is None:
        return ""
    aware = occurred_at.replace(tzinfo=_KST) if occurred_at.tzinfo is None else occurred_at.astimezone(_KST)
    return aware.strftime("%H:%M KST")


def _clean_text(value: str, secret_values: Collection[str], limit: int) -> str:
    masked = redact_secrets(value, secret_values).strip()
    if len(masked) <= limit:
        return masked
    return masked[: max(0, limit - 1)].rstrip() + "…"


def build_discord_embed(
    card: AlertCard,
    *,
    delivery_label: str,
    secret_values: Collection[str] = (),
) -> dict[str, object]:
    """Build a Candidate B human-readable Korean Discord webhook payload."""
    proj = _clean_text(card.project, secret_values, 24).upper() or "QUANTOPS"
    summary = _clean_text(card.summary, secret_values, 180)
    clock = _kst_clock(card.occurred_at)
    footer_text = f"{proj} · {clock}" if clock else proj

    if card.resolved:
        title = _clean_text(f"✅ [해결 · {proj}] {summary}", secret_values, _MAX_EMBED_TITLE)
        base_desc = f"{clock} 정상 확인 · 조치 불필요" if clock else "정상 확인 · 조치 불필요"
        cause = _clean_text(card.cause_hint, secret_values, _MAX_CAUSE_HINT) if card.cause_hint.strip() else ""
        description = f"{base_desc}\n• 참고: {cause}" if cause else base_desc
        embed: dict[str, object] = {
            "title": title,
            "description": _clean_text(description, secret_values, _MAX_EMBED_DESCRIPTION),
            "color": _COLOR_RESOLVED,
            "footer": {"text": footer_text},
        }
        return {"embeds": [embed]}

    if card.tier is AlertTier.P3_API:
        title = _clean_text(f"🔑 [API · {proj}] {summary}", secret_values, _MAX_EMBED_TITLE)
        lines = [f"• 상황: {_clean_text(card.situation, secret_values, 1200)}"]
        if card.operator_action.strip():
            lines.append(f"• 지금 할 일: {_clean_text(card.operator_action, secret_values, 1200)}")
        embed = {
            "title": title,
            "description": _clean_text("\n".join(lines), secret_values, _MAX_EMBED_DESCRIPTION),
            "color": _COLOR_P3,
            "footer": {"text": footer_text},
        }
        return {"embeds": [embed]}

    if card.tier is AlertTier.P2_OPS:
        title = _clean_text(f"📋 [운영 · {proj}] {summary}", secret_values, _MAX_EMBED_TITLE)
        lines = [
            f"• 상황: {_clean_text(card.situation, secret_values, 1200)}",
            f"• 자동 처리: {_clean_text(card.auto_action, secret_values, 1200)}",
            f"• 지금 할 일: {_clean_text(card.operator_action, secret_values, 1200)}",
        ]
        cause = _clean_text(card.cause_hint, secret_values, _MAX_CAUSE_HINT) if card.cause_hint.strip() else ""
        embed = {
            "title": title,
            "description": _clean_text("\n".join(lines), secret_values, _MAX_EMBED_DESCRIPTION),
            "color": _COLOR_P2,
            "footer": {"text": footer_text},
        }
        if cause:
            embed["fields"] = [{"name": "원인 단서", "value": cause[:_MAX_EMBED_FIELD], "inline": True}]
        return {"embeds": [embed]}

    if card.tier is AlertTier.P0_EMERGENCY:
        prefix = f"🚨 [비상 · {proj}]"
        color = _COLOR_P0
    else:
        prefix = f"⚠️ [긴급 · {proj}]"
        color = _COLOR_P1

    title = _clean_text(f"{prefix} {summary}", secret_values, _MAX_EMBED_TITLE)
    lines = [
        f"• 상황: {_clean_text(card.situation, secret_values, 1200)}",
        f"• 자동 처리: {_clean_text(card.auto_action, secret_values, 1200)}",
        f"• 지금 할 일: {_clean_text(card.operator_action, secret_values, 1200)}",
    ]
    fields: list[dict[str, object]] = []
    cause = _clean_text(card.cause_hint, secret_values, _MAX_CAUSE_HINT) if card.cause_hint.strip() else ""
    if cause:
        fields.append({"name": "원인 단서", "value": cause[:_MAX_EMBED_FIELD], "inline": True})
    fields.append(
        {
            "name": "발송",
            "value": _clean_text(delivery_label, secret_values, _MAX_EMBED_FIELD) or "Discord 전용",
            "inline": True,
        }
    )
    embed = {
        "title": title,
        "description": _clean_text("\n".join(lines), secret_values, _MAX_EMBED_DESCRIPTION),
        "color": color,
        "fields": fields,
        "footer": {"text": footer_text},
    }
    return {"embeds": [embed]}


def build_gmail_message(
    card: AlertCard,
    *,
    fallback: bool = False,
    secret_values: Collection[str] = (),
) -> tuple[str, str]:
    """Build matching Candidate B plain-text Gmail ``(subject, body)``."""
    proj = _clean_text(card.project, secret_values, 24).lower() or "quantops"
    summary = _clean_text(card.summary, secret_values, 100)
    tag = "[긴급·폴백]" if fallback else "[비상]"
    subject = _clean_text(f"{tag}[{proj}] {summary}", secret_values, _MAX_GMAIL_SUBJECT)
    clock = _kst_clock(card.occurred_at)
    lines = [
        f"• 상황: {_clean_text(card.situation, secret_values, 1200)}",
        f"• 자동 처리: {_clean_text(card.auto_action, secret_values, 1200)}",
        f"• 지금 할 일: {_clean_text(card.operator_action, secret_values, 1200)}",
    ]
    cause = _clean_text(card.cause_hint, secret_values, _MAX_CAUSE_HINT) if card.cause_hint.strip() else ""
    if cause:
        lines.append(f"• 원인 단서: {cause}")
    if clock:
        lines.append(f"• 시각: {clock}")
    body = _clean_text("\n".join(lines), secret_values, _MAX_GMAIL_BODY)
    return subject, body


def _parse_retry_after(headers: Any, body_bytes: bytes) -> float | None:
    raw_header = headers.get("Retry-After") if headers is not None else None
    if raw_header is not None:
        try:
            parsed = float(str(raw_header).strip())
            if parsed >= 0:
                return parsed
        except ValueError:
            pass
    if body_bytes:
        try:
            decoded = json.loads(body_bytes.decode("utf-8", errors="replace"))
            if isinstance(decoded, dict) and isinstance(decoded.get("retry_after"), (int, float)):
                val = float(decoded["retry_after"])
                if val >= 0:
                    return val
        except ValueError:
            pass
    return None


def _https_post(url: str, data: bytes, headers: Mapping[str, str], timeout_s: float) -> tuple[int, Any, bytes]:
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    path = parts.path + (f"?{parts.query}" if parts.query else "")
    conn = http.client.HTTPSConnection(host, parts.port or 443, timeout=timeout_s)
    try:
        conn.request("POST", path, body=data, headers=dict(headers))
        resp = conn.getresponse()
        return int(resp.status), resp.headers, resp.read()
    finally:
        conn.close()


def send_discord_webhook(
    webhook_url: str,
    payload: Mapping[str, object],
    *,
    timeout_s: float = 10.0,
    opener: Callable[..., Any] | None = None,
) -> ChannelResult:
    """POST ``payload`` to a Discord webhook URL using stdlib HTTPS; never raises."""
    stripped = webhook_url.strip()
    if not stripped:
        return ChannelResult(channel="discord", attempted=False, ok=False, error_code="webhook_not_configured")
    if not is_valid_discord_webhook_url(stripped):
        return ChannelResult(channel="discord", attempted=False, ok=False, error_code="invalid_webhook_url")

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": _USER_AGENT}
    try:
        if opener is not None:
            with opener((stripped, data, headers), timeout=timeout_s) as resp:
                status = int(getattr(resp, "status", 200))
                resp_headers = getattr(resp, "headers", None)
                body_bytes = b""
        else:
            status, resp_headers, body_bytes = _https_post(stripped, data, headers, timeout_s)
        if 200 <= status < 300:
            return ChannelResult(channel="discord", attempted=True, ok=True, http_status=status)
        retry_after = _parse_retry_after(resp_headers, body_bytes) if status == 429 else None
        return ChannelResult(
            channel="discord",
            attempted=True,
            ok=False,
            http_status=status,
            error_code=f"http_{status}",
            retryable=status == 429 or status >= 500,
            retry_after_s=retry_after,
        )
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        body_bytes = b""
        if status == 429:
            try:
                body_bytes = exc.read()
            except OSError:
                body_bytes = b""
        retry_after = _parse_retry_after(exc.headers, body_bytes) if status == 429 else None
        return ChannelResult(
            channel="discord",
            attempted=True,
            ok=False,
            http_status=status,
            error_code=f"http_{status}",
            retryable=status == 429 or status >= 500,
            retry_after_s=retry_after,
        )
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        return ChannelResult(
            channel="discord",
            attempted=True,
            ok=False,
            error_code=type(exc).__name__,
            retryable=True,
        )


def send_gmail(
    config: GmailConfig,
    subject: str,
    body: str,
    *,
    timeout_s: float = 10.0,
    smtp_factory: Callable[..., Any] | None = None,
) -> ChannelResult:
    """Send a plain-text Gmail alert over SMTP SSL or STARTTLS; never raises."""
    if not config.is_configured:
        return ChannelResult(channel="gmail", attempted=False, ok=False, error_code="gmail_not_configured")

    msg = EmailMessage()
    msg["From"] = config.user
    msg["To"] = config.to_addr
    msg["Subject"] = subject
    msg.set_content(body)

    factory = smtp_factory
    if factory is None:
        factory = smtplib.SMTP if config.use_starttls else smtplib.SMTP_SSL
    try:
        with factory(config.host, config.port, timeout=timeout_s) as smtp:
            if config.use_starttls:
                smtp.starttls()
            smtp.login(config.user, config.app_password)
            refused = smtp.send_message(msg)
            if refused:
                return ChannelResult(
                    channel="gmail",
                    attempted=True,
                    ok=False,
                    error_code="recipients_refused",
                    retryable=False,
                )
        return ChannelResult(channel="gmail", attempted=True, ok=True)
    except smtplib.SMTPAuthenticationError:
        return ChannelResult(
            channel="gmail",
            attempted=True,
            ok=False,
            error_code="SMTPAuthenticationError",
            retryable=False,
        )
    except (smtplib.SMTPException, TimeoutError, OSError) as exc:
        return ChannelResult(
            channel="gmail",
            attempted=True,
            ok=False,
            error_code=type(exc).__name__,
            retryable=True,
        )


def dispatch_alert(
    card: AlertCard,
    *,
    discord: DiscordConfig,
    gmail: GmailConfig,
    discord_fallback_due: bool = False,
    secret_values: Collection[str] = (),
    discord_sender: Callable[..., ChannelResult] | None = None,
    gmail_sender: Callable[..., ChannelResult] | None = None,
) -> DispatchResult:
    """Route ``card`` to Discord and (only when eligible) Gmail according to its AlertTier."""
    route = discord_route_for_tier(card.tier)
    d_send = discord_sender if discord_sender is not None else send_discord_webhook
    g_send = gmail_sender if gmail_sender is not None else send_gmail

    delivery_label = "Discord + Gmail" if card.tier is AlertTier.P0_EMERGENCY else "Discord 전용"
    embed = build_discord_embed(card, delivery_label=delivery_label, secret_values=secret_values)
    discord_res = d_send(discord.url_for(route), embed)

    if card.tier is AlertTier.P0_EMERGENCY:
        subject, body = build_gmail_message(card, fallback=False, secret_values=secret_values)
        gmail_res = g_send(gmail, subject, body)
        return DispatchResult(
            tier=card.tier,
            discord_route=route,
            discord=discord_res,
            gmail=gmail_res,
            gmail_fallback_used=False,
        )

    if card.tier is AlertTier.P1_CRITICAL and discord_fallback_due and not discord_res.ok:
        subject, body = build_gmail_message(card, fallback=True, secret_values=secret_values)
        gmail_res = g_send(gmail, subject, body)
        return DispatchResult(
            tier=card.tier,
            discord_route=route,
            discord=discord_res,
            gmail=gmail_res,
            gmail_fallback_used=True,
        )

    reason = "tier_not_eligible" if card.tier in (AlertTier.P2_OPS, AlertTier.P3_API) else "discord_primary_only"
    gmail_res = ChannelResult(channel="gmail", attempted=False, ok=False, error_code=reason)
    return DispatchResult(
        tier=card.tier,
        discord_route=route,
        discord=discord_res,
        gmail=gmail_res,
        gmail_fallback_used=False,
    )


__all__ = [
    "CONTRACT_VERSION",
    "P0_INCIDENT_KEYS",
    "AlertCard",
    "AlertTier",
    "ChannelResult",
    "DiscordConfig",
    "DiscordRoute",
    "DispatchResult",
    "GmailConfig",
    "build_discord_embed",
    "build_gmail_message",
    "classify_tier",
    "discord_route_for_tier",
    "dispatch_alert",
    "is_valid_discord_webhook_url",
    "redact_secrets",
    "send_discord_webhook",
    "send_gmail",
]
