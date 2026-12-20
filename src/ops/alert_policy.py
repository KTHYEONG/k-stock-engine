"""Operator page policy: which incidents mail a human, page text, failure ledger and incident state."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Final

from src.core.time import KRX_TZ
from src.ops.alerts import AlertMessage

__all__ = [
    "DEFAULT_ALERT_POLICY",
    "FAILURE_LEDGER_RELPATH",
    "INCIDENT_STATE_RELPATH",
    "PAGE_TEXT",
    "AlertPolicy",
    "IncidentKind",
    "PageText",
    "audit_incidents",
    "backup_is_stale",
    "build_page",
    "build_resolved",
    "consecutive_failure_days",
    "evaluated_kinds",
    "incident_key",
    "load_open_incidents",
    "record_unit_failure",
    "save_open_incidents",
    "streak_issue_key",
    "unit_incidents",
]

FAILURE_LEDGER_RELPATH: Final = "ops/alerts/failures.jsonl"
INCIDENT_STATE_RELPATH: Final = "ops/alerts/incidents.json"
_EVENTS_RELPATH: Final = "ops/events"
_NEUTRAL_OUTCOMES: Final = frozenset({"SKIPPED"})


class IncidentKind(StrEnum):
    """Incidents that need a human now; one mail per kind per KST day."""

    NO_SEAL = "no_seal"
    EVENTS_UNREADABLE = "events_unreadable"
    BACKUP_STALE = "backup_stale"
    COLLECT_EVE_STREAK = "collect_eve_streak"
    COLLECT_DBSEC_STREAK = "collect_dbsec_streak"
    AUCTION_OPEN_STREAK = "auction_open_streak"
    CREDENTIAL_EXPIRY = "credential_expiry"
    PRESEAL_BLOCKED = "preseal_blocked"
    MORNING_BUDGET = "morning_budget"


_KIND_VALUES: Final = frozenset(kind.value for kind in IncidentKind)


@dataclass(frozen=True, slots=True)
class PageText:
    """Korean page copy; ``{days}`` in any field is the policy streak threshold."""

    summary: str
    what: str
    auto_action: str
    next_step: str


PAGE_TEXT: Final[Mapping[IncidentKind, PageText]] = MappingProxyType({
    IncidentKind.NO_SEAL: PageText(
        summary="장전 매매 결정 미봉인",
        what="오늘 장 시작 전 매매 결정이 봉인되지 않았습니다. 오늘치 결정 체인과 섀도 원장(shadow ledger) 기록이 비어 있습니다. 09시 이후 봉인은 늦은 봉인(late_seal)으로만 기록됩니다. KRX 전일 데이터 조회는 08시 40분에 끝나고, 08시 55분부터는 오늘 실행 세션의 새 결정을 만들지 않습니다(events의 morning reason=decision_deadline). 가장 흔한 원인은 08시 40분까지 KRX 전일 데이터가 없고 증권사 증거 대체 봉인도 거절된 경우(reason=krx_absent_at_deadline, broker_seal_refused 기록)입니다.",
        auto_action="KRX 전일 데이터가 없으면 증권사 증거로 대체 봉인(sealed_from_broker)을 먼저 시도합니다. 늦은 봉인(morning-late)은 아침 봉인이 실패했을 때만 자동 실행됩니다. 08시 40분 이후에는 KRX를 다시 조회하지 않고 기존 증거와 증권사 게이트만 쓰며, 08시 55분이 지나면 새 결정을 거절합니다. KRX 부재나 마감 초과로 끝나면 늦은 봉인은 시작하지 않고 이 알림만 한 번 보냅니다. 장전 동시호가 수집(auction-open)은 봉인 여부와 상관없이 08시 39분 30초에 따로 시작합니다. 결정이 없으므로 주문도 없습니다.",
        next_step="마감 원인 조사는 읽기 전용으로 하세요. kse-morning.timer가 오늘 실행됐는지, 오늘 events의 morning 및 morning_late 기록(reason, polls, poll_errors, krx_poll_cutoff, decision_deadline, broker_seal_refused)과 결정 체인을 확인하세요. 08시 55분 이후에 kse-morning-late를 다시 실행해도 오늘 결정은 만들어지지 않습니다. 원인(KRX 지연, 결정 체인 손상, 메모리 부족 등)을 고치고 다음 거래일 봉인을 확인하세요.",
    ),
    IncidentKind.PRESEAL_BLOCKED: PageText(
        summary="장전 봉인 사전 점검 실패",
        what="08시 30분 봉인 전 07시 30분 읽기 전용 사전 점검이 실패했거나 끝나지 않았습니다. 오늘 events의 preseal 마지막 기록 reason이 항목 ID(KIND_CONSISTENCY, FLOW_FRESHNESS, KIND_RELAY_AGE)이면 그 항목이 실패한 것입니다. 마지막 기록이 DEGRADED incomplete:running_<항목>이면 점검이 그 항목을 실행하던 중 강제 종료된 것이며, 메모리 부족일 가능성이 큽니다.",
        auto_action="없음. 사전 점검은 데이터를 쓰거나 고치지 않고 봉인을 막지도 않습니다. 08시 32분 아침 봉인은 예정대로 실행됩니다.",
        next_step="실패 항목이면 그 원인을 고치세요. 강제 종료였다면 kse-preseal 로그의 check=... status=END peak_rss_mb 줄과 cgroup_limit_mb를 확인하세요. 그다음 08시 32분 아침 봉인을 기다리거나, 봉인이 실패했다면 kse-morning-late를 실행하세요.",
    ),
    IncidentKind.EVENTS_UNREADABLE: PageText(
        summary="작업 결과 기록 판독 불가",
        what="오늘 작업 결과 기록(events)을 읽을 수 없어 일일 감사가 작업 상태를 판단하지 못했습니다.",
        auto_action="없음. 손상된 기록은 자동으로 고치지 않습니다.",
        next_step="서버에서 오늘 events 파일의 손상된 줄을 확인해 복구하세요.",
    ),
    IncidentKind.BACKUP_STALE: PageText(
        summary="오프사이트 백업 2일 이상 중단",
        what="마지막 정상 오프사이트 백업이 2일 이상 지났습니다.",
        auto_action="매일 02:30 백업이 자동으로 재시도됐지만 계속 실패했습니다.",
        next_step="kse-backup 로그에서 Drive 잠금이나 rclone 오류를 확인하고 장외 시간에 백업을 다시 실행하세요.",
    ),
    IncidentKind.COLLECT_EVE_STREAK: PageText(
        summary="저녁 수집 {days}거래일 연속 실패",
        what="저녁 수집(collect-eve)이 {days}거래일 연속 실패했습니다.",
        auto_action="거래일마다 일정대로 자동 재실행됐지만 계속 실패했습니다.",
        next_step="kse-collect-eve 로그에서 공통 원인을 찾아 고치세요. 다음 아침 봉인 입력이 부족해질 수 있습니다.",
    ),
    IncidentKind.COLLECT_DBSEC_STREAK: PageText(
        summary="DB증권 수집 {days}거래일 연속 실패",
        what="DB증권 보조 수집(collect-dbsec)이 {days}거래일 연속 실패했습니다.",
        auto_action="거래일마다 일정대로 자동 재실행됐지만 계속 실패했습니다.",
        next_step="kse-collect-dbsec 로그에서 토큰이나 설정 오류를 확인해 고치세요.",
    ),
    IncidentKind.AUCTION_OPEN_STREAK: PageText(
        summary="장전 동시호가 수집 {days}거래일 연속 실패",
        what="장전 동시호가 수집(auction-open)이 {days}거래일 연속 실패했습니다.",
        auto_action="거래일마다 일정대로 자동 재실행됐지만 계속 실패했습니다.",
        next_step="kse-auction-open 로그와 그날 아침 봉인 여부를 확인해 원인을 고치세요.",
    ),
    IncidentKind.MORNING_BUDGET: PageText(
        summary="장전 봉인 시간 예산 임박",
        what="오늘 아침 실행이 제한 시간의 대부분을 썼거나 09시 전 마지막 몇 분 안에 봉인됐습니다.",
        auto_action="없음. 봉인은 이미 끝났고 자동으로 바뀌는 것은 없습니다.",
        next_step="오늘 events의 morning 기록에서 refresh_build 단계별 시간(build_s, decide_s, shadow_s)을 확인하고 전일 기록과 비교하세요. parse-cache 적중 수가 0이면 파싱 캐시 지문이 바뀐 것입니다.",
    ),
    IncidentKind.CREDENTIAL_EXPIRY: PageText(
        summary="자격증명 만료 임박",
        what="만료가 7일 이내이거나 지난 API 키나 토큰이 있습니다.",
        auto_action="없음. 키는 자동으로 갱신되지 않습니다.",
        next_step="api-manager에서 check --consumer kse로 대상을 확인하고 포털에서 갱신한 뒤, renew --publish로 등록부를 갱신하세요.",
    ),
})


@dataclass(frozen=True, slots=True)
class AlertPolicy:
    """Page/silence contract for unit failures and audit issues; everything unlisted is silent."""

    streak_threshold: int = 3
    streak_lookback_days: int = 14
    backup_stale_after: timedelta = timedelta(days=2)
    recovery_units: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({"kse-morning.service": "kse-morning-late.service"})
    )
    # Units whose deferred exit (host contract C1, exit 75) is itself the day's one critical page.
    deferred_units: Mapping[str, IncidentKind] = field(
        default_factory=lambda: MappingProxyType({"kse-morning.service": IncidentKind.NO_SEAL})
    )
    deferred_exit_status: str = "75"
    critical_units: Mapping[str, IncidentKind] = field(
        default_factory=lambda: MappingProxyType({
            "kse-morning-late.service": IncidentKind.NO_SEAL,
            "kse-preseal.service": IncidentKind.PRESEAL_BLOCKED,
        })
    )
    streak_units: Mapping[str, tuple[str, IncidentKind]] = field(
        default_factory=lambda: MappingProxyType({
            "kse-collect-eve.service": ("collect_eve", IncidentKind.COLLECT_EVE_STREAK),
            "kse-collect-dbsec.service": ("collect_dbsec", IncidentKind.COLLECT_DBSEC_STREAK),
            "kse-auction-open.service": ("auction_open", IncidentKind.AUCTION_OPEN_STREAK),
        })
    )
    audit_unit: str = "kse-daily-audit.service"
    morning_timeout: timedelta = timedelta(minutes=30)
    morning_budget_warn_fraction: float = 0.8
    seal_margin_warn: timedelta = timedelta(minutes=8)
    audit_issue_kinds: Mapping[str, IncidentKind] = field(
        default_factory=lambda: MappingProxyType({
            "decision": IncidentKind.NO_SEAL,
            "events": IncidentKind.EVENTS_UNREADABLE,
            IncidentKind.BACKUP_STALE.value: IncidentKind.BACKUP_STALE,
            IncidentKind.COLLECT_EVE_STREAK.value: IncidentKind.COLLECT_EVE_STREAK,
            IncidentKind.COLLECT_DBSEC_STREAK.value: IncidentKind.COLLECT_DBSEC_STREAK,
            IncidentKind.AUCTION_OPEN_STREAK.value: IncidentKind.AUCTION_OPEN_STREAK,
            "credential_expiry": IncidentKind.CREDENTIAL_EXPIRY,
            IncidentKind.MORNING_BUDGET.value: IncidentKind.MORNING_BUDGET,
        })
    )
    closed_day_kinds: frozenset[IncidentKind] = frozenset({IncidentKind.BACKUP_STALE, IncidentKind.CREDENTIAL_EXPIRY})
    credential_notice_days: tuple[int, ...] = (30, 14)
    credential_page_days: int = 7

    def __post_init__(self) -> None:
        if self.streak_threshold < 1:
            raise ValueError("streak_threshold must be >= 1")
        if self.streak_lookback_days < self.streak_threshold:
            raise ValueError("streak_lookback_days must cover streak_threshold")
        if self.backup_stale_after <= timedelta(0):
            raise ValueError("backup_stale_after must be positive")
        if self.credential_page_days < 1:
            raise ValueError("credential_page_days must be positive")
        if len(set(self.credential_notice_days)) != len(self.credential_notice_days):
            raise ValueError("credential_notice_days must be unique")
        if any(days <= self.credential_page_days for days in self.credential_notice_days):
            raise ValueError("credential_notice_days must be greater than credential_page_days")
        if not 0 < self.morning_budget_warn_fraction < 1:
            raise ValueError("morning_budget_warn_fraction must be in (0, 1)")
        if self.morning_timeout <= timedelta(0):
            raise ValueError("morning_timeout must be positive")
        if self.seal_margin_warn <= timedelta(0):
            raise ValueError("seal_margin_warn must be positive")


DEFAULT_ALERT_POLICY: Final = AlertPolicy()


def streak_issue_key(job: str) -> str:
    """Audit issue key raised when ``job`` hits the consecutive-failure threshold."""
    return f"{job}_streak"


def incident_key(kind: IncidentKind, day: date) -> str:
    """Shared dedup key so the unit and audit paths mail one incident once per KST day."""
    return f"incident|{kind.value}|{day.isoformat()}"


def _format(text: str, policy: AlertPolicy) -> str:
    return text.replace("{days}", str(policy.streak_threshold))


def build_page(kind: IncidentKind, day: date, policy: AlertPolicy = DEFAULT_ALERT_POLICY) -> AlertMessage:
    """``[긴급][kse]`` page with exactly three body lines and the shared incident key."""
    text = PAGE_TEXT[kind]
    body = "\n".join((
        f"무슨 일: {_format(text.what, policy)}",
        f"자동 조치: {_format(text.auto_action, policy)}",
        f"지금 할 일: {_format(text.next_step, policy)}",
    ))
    return AlertMessage(
        subject=f"[긴급][kse] {_format(text.summary, policy)}", body=body, key=incident_key(kind, day)
    )


def build_resolved(
    kind: IncidentKind, day: date, policy: AlertPolicy = DEFAULT_ALERT_POLICY, *, evidence: str = ""
) -> AlertMessage:
    """``해결됨`` notice for a previously paged incident; ``evidence`` adds a ``해소 근거`` line when non-empty."""
    summary = _format(PAGE_TEXT[kind].summary, policy)
    lines = [f"해결됨: {summary}"]
    if evidence:
        lines.append(f"해소 근거: {evidence}")
    return AlertMessage(
        subject=f"[해결][kse] {summary}", body="\n".join(lines),
        key=f"resolved|{kind.value}|{day.isoformat()}",
    )


def audit_incidents(
    open_issues: Iterable[Mapping[str, object]], policy: AlertPolicy = DEFAULT_ALERT_POLICY
) -> tuple[IncidentKind, ...]:
    """Distinct critical incidents among audit issue keys, in first-seen order."""
    found: list[IncidentKind] = []
    for item in open_issues:
        kind = policy.audit_issue_kinds.get(str(item.get("key", "")))
        if kind is not None and kind not in found:
            found.append(kind)
    return tuple(found)


def evaluated_kinds(day_kind: str, policy: AlertPolicy = DEFAULT_ALERT_POLICY) -> frozenset[IncidentKind]:
    """Incident kinds an audit of ``day_kind`` actually checks; only these may resolve."""
    return frozenset(IncidentKind) if day_kind == "trading" else policy.closed_day_kinds


def backup_is_stale(status: Mapping[str, object], now: datetime, policy: AlertPolicy = DEFAULT_ALERT_POLICY) -> bool:
    """True when the last successful backup is at least ``backup_stale_after`` old; False when unknown."""
    raw = status.get("finished_at") if status.get("rc") == 0 else status.get("last_ok_at")
    if not isinstance(raw, str):
        return False
    try:
        last_ok = datetime.fromisoformat(raw)
    except ValueError:
        return False
    if last_ok.tzinfo is None:
        return False
    moment = now if now.tzinfo is not None else now.replace(tzinfo=KRX_TZ)
    return moment - last_ok >= policy.backup_stale_after


def _jsonl_records(path: Path) -> list[dict[str, object]]:
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return []
    records: list[dict[str, object]] = []
    for line in content.splitlines():
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        if isinstance(payload, dict):
            records.append(payload)
    return records


def _latest_outcome(events_root: Path, day: date, job: str) -> str | None:
    target = Path(events_root) / day.strftime("%Y-%m") / f"{day.isoformat()}.jsonl"
    latest: str | None = None
    for record in _jsonl_records(target):
        if record.get("job") == job:
            latest = str(record.get("outcome"))
    return latest


def _failure_days(failures_path: Path, unit: str) -> set[date]:
    days: set[date] = set()
    for record in _jsonl_records(failures_path):
        if record.get("unit") != unit:
            continue
        try:
            days.add(date.fromisoformat(str(record.get("date"))))
        except ValueError:
            continue
    return days


def consecutive_failure_days(
    job: str,
    unit: str,
    *,
    today: date,
    data_root: Path,
    policy: AlertPolicy = DEFAULT_ALERT_POLICY,
) -> int:
    """Failed run days ending today; a day fails when its unit failed and no later OK outcome exists.

    Days without evidence or only ``SKIPPED`` (weekends, holidays) are neutral; an exit-0 ``DEGRADED``
    breaks the streak. Returns 0 when today itself has not failed.
    """
    root = Path(data_root)
    failed = _failure_days(root / FAILURE_LEDGER_RELPATH, unit)
    events_root = root / _EVENTS_RELPATH
    count = 0
    for offset in range(policy.streak_lookback_days):
        day = today - timedelta(days=offset)
        outcome = _latest_outcome(events_root, day, job)
        if day in failed and outcome != "OK":
            count += 1
            continue
        if offset == 0:
            return 0
        if outcome is None or outcome in _NEUTRAL_OUTCOMES:
            continue
        break
    return count


def unit_incidents(
    unit: str,
    *,
    today: date,
    data_root: Path,
    audit_critical: Collection[str] = (),
    exit_status: str = "",
    policy: AlertPolicy = DEFAULT_ALERT_POLICY,
) -> tuple[IncidentKind, ...]:
    """Critical incidents implied by one unit failure already recorded in the failure ledger.

    A deferred exit (``policy.deferred_exit_status``) pages only for ``policy.deferred_units`` and is
    otherwise silent: it is expected no-action, not a failure.
    """
    if exit_status == policy.deferred_exit_status:
        deferred = policy.deferred_units.get(unit)
        return (deferred,) if deferred is not None else ()
    if unit in policy.recovery_units:
        return ()
    critical = policy.critical_units.get(unit)
    if critical is not None:
        return (critical,)
    streak = policy.streak_units.get(unit)
    if streak is not None:
        job, kind = streak
        days = consecutive_failure_days(job, unit, today=today, data_root=data_root, policy=policy)
        return (kind,) if days >= policy.streak_threshold else ()
    if unit == policy.audit_unit:
        return tuple(IncidentKind(value) for value in audit_critical if value in _KIND_VALUES)
    return ()


def record_unit_failure(
    data_root: Path,
    *,
    unit: str,
    result: str,
    exit_status: str,
    cause: str,
    now: datetime,
) -> None:
    """Append one unit failure to the ledger the streak policy and the ops check read."""
    moment = now if now.tzinfo is not None else now.replace(tzinfo=KRX_TZ)
    kst = moment.astimezone(KRX_TZ)
    record = {
        "ts": kst.isoformat(timespec="seconds"), "date": kst.date().isoformat(), "unit": unit,
        "result": result, "exit_status": exit_status, "cause": cause,
    }
    target = Path(data_root) / FAILURE_LEDGER_RELPATH
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_open_incidents(data_root: Path) -> dict[IncidentKind, str]:
    """Paged incidents not yet announced as resolved, mapped to the day first paged."""
    try:
        payload = json.loads((Path(data_root) / INCIDENT_STATE_RELPATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    raw = payload.get("open") if isinstance(payload, dict) else None
    if not isinstance(raw, dict):
        return {}
    return {IncidentKind(key): str(value) for key, value in raw.items() if key in _KIND_VALUES}


def save_open_incidents(data_root: Path, incidents: Mapping[IncidentKind, str]) -> None:
    """Atomically replace the open incident state."""
    target = Path(data_root) / INCIDENT_STATE_RELPATH
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"open": {kind.value: day for kind, day in sorted(incidents.items())}}
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=str(target.parent), prefix=".incidents.", suffix=".tmp", delete=False
    ) as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, target)
