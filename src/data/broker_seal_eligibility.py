"""Broker index/ETF series compare and fail-closed seal eligibility (shadow only).

The KRX side rows must carry their configured identity: hedge/trend rows get ``index_name`` and
``ticker`` (the inverse ETF) added by the caller, the cash row gets ``ticker``.
"""

from __future__ import annotations

import json
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

from src.data.broker_daily_panel import BROKER_COMPARE_DIR, _atomic_write

__all__ = [
    "BROKER_SEAL_ELIGIBILITY_FILE",
    "BROKER_SERIES_COMPARE_DIR",
    "BrokerSealPolicy",
    "SealEligibility",
    "compare_series_session",
    "evaluate_seal_eligibility",
    "is_broker_primary",
    "load_broker_seal_policy",
    "write_series_compare",
]

BROKER_SERIES_COMPARE_DIR: Final = "broker_shadow/series_compare"
BROKER_SEAL_ELIGIBILITY_FILE: Final = "broker_shadow/eligibility.json"
_RATIO_TOLERANCE: Final = 1e-6
_OHLC_FIELDS: Final = ("open", "high", "low")


class BrokerSealPolicy(BaseModel):
    """Thresholds and identity of the broker series evidence used for seal eligibility."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index_codes: dict[str, str]
    series_etfs: tuple[str, ...]
    base_eq_min: float = Field(ge=0.0, le=1.0)
    close_eq_min: float = Field(ge=0.0, le=1.0)
    ohlc_eq_min: float = Field(ge=0.0, le=1.0)
    volume_eq_min: float = Field(ge=0.0, le=1.0)
    value_rel_p99_max: float = Field(ge=0.0, le=1.0)
    index_abs_diff_max: float = Field(ge=0.0)
    index_scale: Decimal
    min_evidence_sessions: int = Field(ge=1)
    min_tradable_share: float = Field(ge=0.0, le=1.0)
    broker_primary_from: date | None = None
    max_eligibility_age_days: int = Field(default=4, ge=1)


def is_broker_primary(policy: BrokerSealPolicy, today: date) -> bool:
    """Return True when ``today`` is on or after the typed ``broker_primary_from`` cutover date."""
    return policy.broker_primary_from is not None and today >= policy.broker_primary_from


def load_broker_seal_policy(path: Path) -> BrokerSealPolicy:
    """Parse the TOML; raises ValueError on unknown keys, missing keys or invalid values."""
    try:
        with open(path, "rb") as handle:
            raw = tomllib.load(handle)
    except OSError as exc:
        raise ValueError(f"broker-seal config is unreadable: {path}") from exc
    except ValueError as exc:
        raise ValueError(f"broker-seal config is invalid TOML: {path}") from exc
    try:
        return BrokerSealPolicy.model_validate(raw)
    except ValueError as exc:
        raise ValueError(f"broker-seal config is invalid: {exc}") from exc


@dataclass(frozen=True)
class SealEligibility:
    eligible: bool
    reasons: tuple[str, ...]
    evidence_sessions: tuple[str, ...]
    evaluated_at: str


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _broker_number(value: object) -> float | None:
    # DB CHARTDAY returns prices as decimal strings ("776.22"); a non-numeric string is absent, never zero.
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    return _finite_float(value)


def _broker_prices(rows: object) -> dict[str, dict[str, object]]:
    prices: dict[str, dict[str, object]] = {}
    if not isinstance(rows, list):
        return prices
    for row in rows:
        if isinstance(row, Mapping) and isinstance(row.get("code"), str):
            prices.setdefault(str(row["code"]), dict(row))
    return prices


def compare_series_session(
    *,
    payload: Mapping[str, Any],
    hedge: Mapping[str, Any] | None,
    trend: Mapping[str, Any] | None,
    cash: Mapping[str, Any] | None,
    policy: BrokerSealPolicy,
    session: date,
) -> dict[str, object]:
    """Compare broker index and series-ETF closes with the KRX Silver rows of one session."""
    broker = _broker_prices(payload.get("rows"))
    scale = float(policy.index_scale)
    krx_index: dict[str, float] = {}
    krx_etf: dict[str, float] = {}
    for row in (hedge, trend):
        if row is None:
            continue
        name = row.get("index_name")
        level = _finite_float(row.get("index_level"))
        if isinstance(name, str) and level is not None:
            krx_index[name] = level
        ticker = row.get("ticker")
        inverse = _finite_float(row.get("inverse_close"))
        if isinstance(ticker, str) and inverse is not None:
            krx_etf[ticker] = inverse
    if cash is not None:
        ticker = cash.get("ticker")
        close = _finite_float(cash.get("cash_close"))
        if isinstance(ticker, str) and close is not None:
            krx_etf[ticker] = close

    index_abs_diff: dict[str, float | None] = {}
    index_ratio: dict[str, float | None] = {}
    missing: list[str] = []
    for name, code in policy.index_codes.items():
        broker_level = _broker_number(broker.get(code, {}).get("Prpr"))
        krx_level = krx_index.get(name)
        if broker_level is None or krx_level is None or krx_level == 0.0:
            index_abs_diff[name] = None
            index_ratio[name] = None
            missing.append(name)
            continue
        scaled = broker_level * scale
        index_abs_diff[name] = abs(scaled - krx_level)
        index_ratio[name] = scaled / krx_level

    etf_close_eq: dict[str, bool | None] = {}
    for ticker in policy.series_etfs:
        broker_close = _broker_number(broker.get(ticker, {}).get("Prpr"))
        krx_close = krx_etf.get(ticker)
        if broker_close is None or krx_close is None:
            etf_close_eq[ticker] = None
            missing.append(ticker)
            continue
        etf_close_eq[ticker] = broker_close == krx_close

    return {
        "session": session.isoformat(),
        "index_abs_diff": index_abs_diff,
        "index_ratio": index_ratio,
        "etf_close_eq": etf_close_eq,
        "missing": missing,
    }


def write_series_compare(report: Mapping[str, object], *, state_root: Path, session: date) -> Path | None:
    """Atomic JSON write, once per session; returns None when a complete report already exists.

    A stored report with missing entries (or an unreadable one) is replaced, since the missing side can arrive later.
    """
    target = Path(state_root) / BROKER_SERIES_COMPARE_DIR / f"{session.isoformat()}.json"
    if target.exists():
        existing = _read_json(target)
        if existing is not None and not existing.get("missing"):
            return None

    def _write(temporary: str) -> None:
        Path(temporary).write_text(json.dumps(report, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    _atomic_write(target, _write)
    return target


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def _as_mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, dict) else {}


def _series_violations(series: Mapping[str, Any], policy: BrokerSealPolicy) -> list[str]:
    reasons: list[str] = []
    diffs = _as_mapping(series.get("index_abs_diff"))
    ratios = _as_mapping(series.get("index_ratio"))
    for name in policy.index_codes:
        diff = _finite_float(diffs.get(name))
        ratio = _finite_float(ratios.get(name))
        if diff is None or ratio is None:
            reasons.append(f"series_missing:{name}")
            continue
        if abs(ratio - 1.0) > _RATIO_TOLERANCE:
            reasons.append(f"index_scale_mismatch:{name}")
        if diff > policy.index_abs_diff_max:
            reasons.append(f"index_diff:{name}")
    closes = _as_mapping(series.get("etf_close_eq"))
    for ticker in policy.series_etfs:
        value = closes.get(ticker)
        if value is None:
            reasons.append(f"series_missing:{ticker}")
        elif value is not True:
            reasons.append(f"etf_close:{ticker}")
    return reasons


def _broker_violations(compare: Mapping[str, Any], policy: BrokerSealPolicy) -> list[str]:
    reasons: list[str] = []
    checks = (
        ("base_eq_rate", policy.base_eq_min, "base_eq"),
        ("close_eq_rate", policy.close_eq_min, "close_eq"),
        ("volume_eq_rate", policy.volume_eq_min, "volume_eq"),
    )
    for key, minimum, label in checks:
        value = _finite_float(compare.get(key))
        if value is None or value < minimum:
            reasons.append(label)
    for field in _OHLC_FIELDS:
        value = _finite_float(compare.get(f"{field}_eq_rate"))
        if value is None or value < policy.ohlc_eq_min:
            reasons.append(f"ohlc_eq:{field}")
    value_p99 = _finite_float(compare.get("value_rel_p99"))
    if value_p99 is None or value_p99 > policy.value_rel_p99_max:
        reasons.append("value_rel_p99")
    return reasons


def evaluate_seal_eligibility(*, state_root: Path, policy: BrokerSealPolicy, now: datetime) -> SealEligibility:
    """Fail-closed verdict over the newest sessions that have both broker and series compare evidence."""
    broker_dir = Path(state_root) / BROKER_COMPARE_DIR
    series_dir = Path(state_root) / BROKER_SERIES_COMPARE_DIR
    both = sorted(
        {path.stem for path in broker_dir.glob("*.json")} & {path.stem for path in series_dir.glob("*.json")},
        reverse=True,
    )
    evidence: list[str] = []
    reasons: list[str] = []
    for iso in both:
        if len(evidence) == policy.min_evidence_sessions:
            break
        compare = _read_json(broker_dir / f"{iso}.json")
        series = _read_json(series_dir / f"{iso}.json")
        if compare is None or series is None or compare.get("missed") is True:
            continue
        evidence.append(iso)
        reasons.extend(_broker_violations(compare, policy))
        reasons.extend(_series_violations(series, policy))
    if not evidence:
        reasons.append("no_evidence")
    unique = tuple(dict.fromkeys(reasons))
    verdict = SealEligibility(
        eligible=not unique,
        reasons=unique,
        evidence_sessions=tuple(evidence),
        evaluated_at=now.isoformat(),
    )
    payload = {
        "eligible": verdict.eligible,
        "reasons": list(verdict.reasons),
        "evidence_sessions": list(verdict.evidence_sessions),
        "evaluated_at": verdict.evaluated_at,
    }
    target = Path(state_root) / BROKER_SEAL_ELIGIBILITY_FILE

    def _write(temporary: str) -> None:
        Path(temporary).write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    _atomic_write(target, _write)
    return verdict
