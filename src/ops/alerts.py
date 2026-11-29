"""Operator alert layer: message building, redaction, dedup, outbox and Gmail delivery."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import smtplib
import tempfile
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from email.message import EmailMessage
from enum import Enum
from pathlib import Path
from typing import Final, Protocol
from unicodedata import category

from src.config.secrets import read_secret
from src.core.time import KRX_TZ

__all__ = [
    "AlertMessage",
    "AlertSender",
    "DiscordRouterSender",
    "DispatchOutcome",
    "GmailSender",
    "collect_secret_values",
    "count_undelivered",
    "dispatch",
    "drain_outbox",
    "failure_cause",
    "redact",
    "sender_from_env",
]

_LOG = logging.getLogger(__name__)

_MASK: Final = "***"
_MAX_SUBJECT: Final = 120
_MAX_BODY: Final = 4000
_SUPPRESS_WINDOW: Final = timedelta(hours=24)
_GMAIL_HOST: Final = "smtp.gmail.com"
_GMAIL_PORT: Final = 465
_CAUSE_MAX_CHARS: Final = 300
_SUBJECT_TAGS: Final = ("[kse]", "[긴급][kse]", "[해결][kse]", "[알림][kse]")
_CAUSE_RE: Final = re.compile(r"(Error|Exception|Traceback|CRITICAL|FATAL|FAIL)", re.IGNORECASE)

_BEARER_RE: Final = re.compile(r"(Bearer\s+)[^\s\"'`,;}\]]+", re.IGNORECASE)
_CRED_RE: Final = re.compile(
    r"""(?P<prefix>(?<![\w.\-])["']?[\w.\-]*(?:key|secret|password|token)["']?[ \t]*(?:=>|:|=)[ \t]*)"""
    r"""(?P<value>"(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*'|[^\s"'`,;}\]]+)""",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class AlertMessage:
    """One operator notification with its de-duplication identity."""

    subject: str
    body: str
    key: str


class DispatchOutcome(Enum):
    """Delivery result of a dispatch call."""

    SENT = "SENT"
    SUPPRESSED = "SUPPRESSED"
    QUEUED = "QUEUED"


class AlertSender(Protocol):
    """Delivery backend; raises on delivery failure."""

    def send(self, subject: str, body: str) -> None: ...


@dataclass(frozen=True, slots=True)
class GmailSender:
    """Gmail delivery backend over SMTP SSL."""

    user: str = field(repr=False)
    app_password: str = field(repr=False)
    to_addr: str = field(repr=False)

    def send(self, subject: str, body: str) -> None:
        message = EmailMessage()
        message["From"] = self.user
        message["To"] = self.to_addr
        message["Subject"] = subject
        message.set_content(body)
        with smtplib.SMTP_SSL(_GMAIL_HOST, _GMAIL_PORT, timeout=10) as smtp:
            smtp.login(self.user, self.app_password)
            refused = smtp.send_message(message)
            if refused:
                raise smtplib.SMTPRecipientsRefused(refused)


def _read_optional_secret(name: str, environ: Mapping[str, str] | None) -> str:
    if environ is not None:
        return environ.get(name, "").strip()
    try:
        return read_secret(name, default="").strip()
    except Exception:
        return ""


def _parse_kse_body(body: str) -> tuple[str, str, str]:
    situation = ""
    auto_action = "없음"
    next_step = "서버 로그를 확인하세요."
    for raw in body.splitlines():
        line = raw.strip()
        if line.startswith("무슨 일:"):
            situation = line.partition(":")[2].strip()
        elif line.startswith("자동 조치:"):
            auto_action = line.partition(":")[2].strip()
        elif line.startswith("지금 할 일:"):
            next_step = line.partition(":")[2].strip()
    return situation or body.strip(), auto_action, next_step


def _strip_subject_tag(subject: str) -> str:
    for tag in _SUBJECT_TAGS:
        if subject.startswith(tag):
            return subject[len(tag) :].strip()
    return subject.strip()


@dataclass(frozen=True, slots=True)
class DiscordRouterSender:
    """Discord-primary + Gmail P0-only sender backed by ``host_alert_contract``."""

    critical_url: str = field(default="", repr=False)
    ops_url: str = field(default="", repr=False)
    api_url: str = field(default="", repr=False)
    gmail_user: str = field(default="", repr=False)
    gmail_app_password: str = field(default="", repr=False)
    gmail_to: str = field(default="", repr=False)

    def send(self, subject: str, body: str) -> None:
        self.send_message(subject, body, key="", fallback_due=False)

    def send_message(self, subject: str, body: str, *, key: str = "", fallback_due: bool = False) -> None:
        from src.ops.host_alert_contract import (
            AlertCard,
            DiscordConfig,
            GmailConfig,
            classify_tier,
            dispatch_alert,
        )

        parts = key.split("|")
        prefix = parts[0] if len(parts) >= 2 else ""
        kind = parts[1] if len(parts) >= 2 else ""
        resolved = prefix == "resolved" or subject.startswith("[해결]")
        api_notice = prefix == "credential_notice" or kind == "credential_expiry" or subject.startswith("[알림]")
        ops_only = kind == "backup_stale"

        tier = classify_tier("kse", kind, resolved=resolved, api_notice=api_notice, ops_only=ops_only)
        situation, auto_action, next_step = _parse_kse_body(body)
        card = AlertCard(
            project="kse",
            summary=_strip_subject_tag(subject),
            tier=tier,
            situation=situation,
            auto_action=auto_action,
            operator_action=next_step,
            occurred_at=datetime.now(KRX_TZ),
            resolved=resolved,
        )
        ops = self.ops_url or self.critical_url
        api = self.api_url or ops
        res = dispatch_alert(
            card,
            discord=DiscordConfig(critical_url=self.critical_url, ops_url=ops, api_url=api),
            gmail=GmailConfig(user=self.gmail_user, app_password=self.gmail_app_password, to_addr=self.gmail_to),
            discord_fallback_due=fallback_due,
        )
        if not res.any_delivered:
            raise OSError(f"kse alert delivery failed discord={res.discord.error_code} gmail={res.gmail.error_code}")


def sender_from_env(environ: Mapping[str, str] | None = None) -> AlertSender | None:
    """Discord-primary router when Discord webhooks are set, else Gmail sender; None when unconfigured."""
    critical = _read_optional_secret("ALERT_DISCORD_WEBHOOK_CRITICAL", environ) or _read_optional_secret(
        "QUANTOPS_SERVER_DISCORD_WEBHOOK_CRITICAL", environ
    )
    ops = _read_optional_secret("ALERT_DISCORD_WEBHOOK_OPS", environ) or _read_optional_secret(
        "QUANTOPS_SERVER_DISCORD_WEBHOOK_OPS", environ
    )
    api = _read_optional_secret("ALERT_DISCORD_WEBHOOK_API", environ) or _read_optional_secret(
        "QUANTOPS_SERVER_DISCORD_WEBHOOK_API", environ
    )

    if environ is None:
        try:
            user = read_secret("ALERT_GMAIL_USER", default="")
            password = read_secret("ALERT_GMAIL_APP_PASSWORD", default="")
            to_addr = read_secret("ALERT_GMAIL_TO", default="")
        except Exception as exc:
            _LOG.warning("[SYS] alert sender unavailable error=%s", type(exc).__name__)
            user, password, to_addr = "", "", ""
    else:
        user = environ.get("ALERT_GMAIL_USER", "")
        password = environ.get("ALERT_GMAIL_APP_PASSWORD", "")
        to_addr = environ.get("ALERT_GMAIL_TO", "")

    if critical or ops or api:
        return DiscordRouterSender(
            critical_url=critical,
            ops_url=ops,
            api_url=api,
            gmail_user=user,
            gmail_app_password=password,
            gmail_to=to_addr,
        )
    if not user.strip() or not password.strip() or not to_addr.strip():
        return None
    return GmailSender(user=user, app_password=password, to_addr=to_addr)


def collect_secret_values(environ: Mapping[str, str]) -> frozenset[str]:
    """Env values whose key name looks credential-shaped and length >= 6."""
    found: set[str] = set()
    for name, value in environ.items():
        if not isinstance(name, str) or not isinstance(value, str):
            continue
        if len(value) < 6:
            continue
        upper = name.upper()
        if upper == "ECOS_API" or "WEBHOOK" in upper or upper.endswith(("KEY", "SECRET", "PASSWORD", "TOKEN")):
            found.add(value)
    return frozenset(found)


def redact(text: str, secret_values: Collection[str]) -> str:
    """Mask configured secret values and credential-shaped key/value pairs."""
    candidates = sorted(
        {v for v in secret_values if isinstance(v, str) and len(v) >= 6},
        key=len,
        reverse=True,
    )
    for value in candidates:
        text = text.replace(value, _MASK)
    text = _BEARER_RE.sub(r"\1" + _MASK, text)
    def mask_pair(match: re.Match[str]) -> str:
        value = match.group("value")
        quote = value[0] if value[0] in "\"'" else ""
        return match.group("prefix") + quote + _MASK + quote

    return _CRED_RE.sub(mask_pair, text)


def _as_kst(now: datetime) -> datetime:
    if now.tzinfo is None:
        return now.replace(tzinfo=KRX_TZ)
    return now.astimezone(KRX_TZ)


def _normalize_subject(subject: str) -> str:
    single = _sanitize_line(" ".join(subject.split()))
    if not single.startswith(_SUBJECT_TAGS):
        single = "[kse] " + single
    return single[:_MAX_SUBJECT]


def _sanitize_line(line: str) -> str:
    cleaned = line.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
    return "".join(ch if ch == "\t" or category(ch) not in ("Cc", "Cs") else "?" for ch in cleaned)


def failure_cause(journal_tail: str) -> str:
    """Last error-looking journal line, else the last non-empty one, sanitized and length-bounded."""
    lines = [_sanitize_line(line) for line in journal_tail.splitlines()]
    stripped = [line.strip() for line in lines if line.strip()]
    if not stripped:
        return "(no journal output)"
    matches = [line for line in stripped if _CAUSE_RE.search(line)]
    return (matches[-1] if matches else stripped[-1])[:_CAUSE_MAX_CHARS]


def _ledger_path(alerts_dir: Path) -> Path:
    return Path(alerts_dir) / "sent.jsonl"


def _outbox_dir(alerts_dir: Path) -> Path:
    return Path(alerts_dir) / "outbox"


def _is_suppressed(key: str, alerts_dir: Path, now: datetime) -> bool:
    moment = _as_kst(now)
    try:
        content = _ledger_path(alerts_dir).read_text(encoding="utf-8")
    except OSError:
        return False
    for line in content.splitlines():
        try:
            entry = json.loads(line)
            stamp = datetime.fromisoformat(str(entry["ts"]))
            entry_key = str(entry["key"])
        except (ValueError, KeyError, TypeError):
            continue
        if entry_key != key:
            continue
        aware = stamp if stamp.tzinfo is not None else stamp.replace(tzinfo=KRX_TZ)
        delta = (moment - aware).total_seconds()
        if 0 <= delta < _SUPPRESS_WINDOW.total_seconds():
            return True
    return False


def _append_ledger(alerts_dir: Path, now: datetime, key: str, subject: str) -> None:
    target = _ledger_path(alerts_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    moment = _as_kst(now)
    record = {"ts": moment.isoformat(), "key": key, "subject": subject}
    serialized = json.dumps(record, ensure_ascii=True) + "\n"
    with target.open("a", encoding="utf-8") as handle:
        handle.write(serialized)
        handle.flush()
        os.fsync(handle.fileno())


def _enqueue(alerts_dir: Path, now: datetime, subject: str, body: str, key: str) -> None:
    outbox = _outbox_dir(alerts_dir)
    outbox.mkdir(parents=True, exist_ok=True)
    moment = _as_kst(now)
    stamp = moment.astimezone(UTC).strftime("%Y%m%dT%H%M%S-%fZ")
    digest = hashlib.sha256(key.encode("utf-8", errors="surrogatepass")).hexdigest()[:12]
    payload = {"subject": subject, "body": body, "key": key, "enqueued_at": moment.isoformat()}
    serialized = json.dumps(payload, ensure_ascii=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=str(outbox), prefix=".outbox.", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
            os.fchmod(handle.fileno(), 0o600)
        os.replace(temporary, outbox / f"{stamp}-{digest}.json")
        temporary = None
        directory_fd = os.open(outbox, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                _LOG.debug("[SYS] alert outbox tmp cleanup failed")


def dispatch(
    message: AlertMessage,
    *,
    sender: AlertSender | None,
    alerts_dir: Path,
    now: datetime,
    secret_values: Collection[str] = (),
) -> DispatchOutcome:
    """Redact, de-duplicate, send; undeliverable messages are queued."""
    subject = _normalize_subject(redact(message.subject, secret_values))
    body = redact(message.body, secret_values).encode("utf-8", errors="replace").decode("utf-8")[:_MAX_BODY]
    key = message.key
    try:
        suppressed = _is_suppressed(key, Path(alerts_dir), now)
    except (OSError, ValueError, TypeError):
        _LOG.debug("[SYS] alert ledger unreadable")
        suppressed = False
    if suppressed:
        _LOG.info("[SYS] alert outcome=SUPPRESSED")
        return DispatchOutcome.SUPPRESSED
    if sender is None:
        try:
            _enqueue(Path(alerts_dir), now, subject, body, key)
        except (OSError, ValueError, TypeError):
            _LOG.debug("[SYS] alert enqueue failed")
        _LOG.info("[SYS] alert outcome=QUEUED")
        return DispatchOutcome.QUEUED
    delivered = False
    for attempt in range(1, 3):
        try:
            if isinstance(sender, DiscordRouterSender):
                sender.send_message(subject, body, key=key, fallback_due=False)
            else:
                sender.send(subject, body)
            delivered = True
            break
        except (smtplib.SMTPException, OSError, TimeoutError) as exc:
            code = getattr(exc, "smtp_code", None)
            _LOG.warning(
                "[SYS] alert send attempt failed attempt=%d error=%s smtp_code=%s",
                attempt, type(exc).__name__, code if code is not None else "-",
            )
            continue
    if delivered:
        try:
            _append_ledger(Path(alerts_dir), now, key, subject)
        except (OSError, ValueError, TypeError):
            _LOG.debug("[SYS] alert ledger append failed")
        _LOG.info("[SYS] alert outcome=SENT")
        return DispatchOutcome.SENT
    try:
        _enqueue(Path(alerts_dir), now, subject, body, key)
    except (OSError, ValueError, TypeError):
        _LOG.debug("[SYS] alert enqueue failed")
    _LOG.info("[SYS] alert outcome=QUEUED")
    return DispatchOutcome.QUEUED


def drain_outbox(
    *,
    sender: AlertSender | None,
    alerts_dir: Path,
    secret_values: Collection[str] = (),
    max_items: int = 20,
    now: datetime | None = None,
) -> int:
    """Re-deliver queued messages oldest-first; returns the number delivered."""
    if sender is None or max_items <= 0:
        return 0
    try:
        names = sorted(path.name for path in _outbox_dir(alerts_dir).iterdir() if path.is_file())
    except OSError:
        _LOG.debug("[SYS] alert outbox unreadable")
        return 0
    delivered = 0
    for name in names:
        if delivered >= max_items:
            break
        if not name.endswith(".json"):
            continue
        path = _outbox_dir(alerts_dir) / name
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not all(
                isinstance(payload.get(field), str) for field in ("subject", "body", "key", "enqueued_at")
            ):
                continue
            subject = _normalize_subject(redact(payload["subject"], secret_values))
            body = redact(payload["body"], secret_values).encode("utf-8", errors="replace").decode("utf-8")[:_MAX_BODY]
            key = payload["key"]
        except (OSError, ValueError, KeyError, TypeError):
            _LOG.debug("[SYS] alert outbox corrupt file skipped")
            continue
        moment = now if now is not None else datetime.now(KRX_TZ)
        if _is_suppressed(key, alerts_dir, moment):
            # The same cause already reached the operator inside the window; re-sending only adds noise.
            try:
                path.unlink()
            except OSError:
                _LOG.debug("[SYS] alert outbox delete failed")
                break
            _LOG.info("[SYS] alert outcome=SUPPRESSED source=outbox")
            continue
        try:
            if isinstance(sender, DiscordRouterSender):
                fallback_due = False
                try:
                    enqueued_at = datetime.fromisoformat(str(payload["enqueued_at"]))
                    aware_enq = enqueued_at if enqueued_at.tzinfo is not None else enqueued_at.replace(tzinfo=KRX_TZ)
                    fallback_due = (moment - aware_enq).total_seconds() >= 900.0
                except ValueError:
                    fallback_due = False
                sender.send_message(subject, body, key=key, fallback_due=fallback_due)
            else:
                sender.send(subject, body)
        except (smtplib.SMTPException, OSError, TimeoutError) as exc:
            code = getattr(exc, "smtp_code", None)
            _LOG.log(
                logging.WARNING if delivered == 0 else logging.INFO,
                "[SYS] alert drain stopped delivered=%d error=%s smtp_code=%s",
                delivered, type(exc).__name__, code if code is not None else "-",
            )
            break
        delivered += 1
        try:
            _append_ledger(alerts_dir, moment, key, subject)
        except (OSError, ValueError, TypeError):
            _LOG.debug("[SYS] alert ledger append failed")
        try:
            path.unlink()
        except OSError:
            _LOG.debug("[SYS] alert outbox delete failed")
            break
        _LOG.info("[SYS] alert outcome=SENT")
    return delivered


def count_undelivered(alerts_dir: Path) -> int:
    """Number of queued messages; 0 when the directory does not exist."""
    try:
        outbox = _outbox_dir(alerts_dir)
        if not outbox.is_dir():
            return 0
        return sum(1 for path in outbox.iterdir() if path.is_file() and path.name.endswith(".json"))
    except OSError:
        _LOG.debug("[SYS] alert count failed")
        return 0
