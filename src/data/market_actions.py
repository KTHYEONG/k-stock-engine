"""Point-in-time exchange market actions: delisting, liquidation trading, administrative issues."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import polars as pl

from src.core.digest import dataset_digest
from src.core.pit import PITDataError
from src.core.time import KRX_TZ, SessionCalendar
from src.data.dart_disclosures import iter_disclosure_records
from src.data.datasets import DatasetIdentity, DatasetLayer, publish_dataset
from src.data.evidence_sources import KRX_DAILY_MARKET_SOURCE
from src.data.jobs.kind import normalize_kind_title
from src.data.kind_notices import (
    iter_kind_notices,
    kind_covered_through,
    kind_source_digest,
    parse_kind_administrative_form,
    parse_kind_delisting_form,
    read_kind_document,
    require_kind_coverage,
)
from src.data.payload_store import read_payload
from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog
from src.data.session_index import SessionIndex

__all__ = [
    "MarketActionKind",
    "classify_market_action_title",
    "corp_bridge_digest",
    "daily_flags_source_digest",
    "disclosure_source_digest",
    "market_actions_dataset_inputs",
    "materialize_market_actions",
]

REVISION = "market-actions-v11"

_LOG = logging.getLogger(__name__)

_SCHEMA: dict[str, Any] = {
    "instrument_id": pl.String,
    "ticker": pl.String,
    "kind": pl.String,
    "source": pl.String,
    "rcept_no": pl.String,
    "announced_on": pl.Date,
    "available_at": pl.Datetime("us", "Asia/Seoul"),
    "effective_start": pl.Date,
    "effective_end": pl.Date,
    "cancellation": pl.Boolean,
    "policy_version": pl.String,
}

_ADMIN_FLAG_VALUES = frozenset({"관리종목(소속부없음)", "투자주의환기종목(소속부없음)"})

_BRACKET_TAG = re.compile(r"\[[^\[\]]*\]")


class MarketActionKind(StrEnum):
    """Exchange notices that change whether an instrument may be entered."""

    DELISTING_DECIDED = "delisting_decided"
    LIQUIDATION_TRADING = "liquidation_trading"
    ADMINISTRATIVE_DESIGNATED = "administrative_designated"
    ADMINISTRATIVE_RELEASED = "administrative_released"
    TRADING_HALTED = "trading_halted"
    TRADING_RESUMED = "trading_resumed"


def _base_title(report_nm: str) -> str:
    """Return the title without bracket tags such as corrections."""
    return _BRACKET_TAG.sub("", report_nm or "").strip()


def _is_withdrawal_title(base: str) -> bool:
    """Whether a stripped title withdraws a previous notice."""
    return any(marker in base for marker in ("공시번복", "취소", "철회", "무효"))


def _is_liquidation_resumption_title(base: str) -> bool:
    """Whether a title announces resumed liquidation trading after a reversed suspension order."""
    compact = "".join(base.split())
    return "정리매매" in compact and ("재개" in compact or "개시" in compact) and "상장폐지" in compact


def _is_delisting_cancellation_title(base: str) -> bool:
    """Whether a stripped title withdraws or court-suspends a delisting decision."""
    if "상장폐지" not in base or _is_liquidation_resumption_title(base):
        return False
    return _is_withdrawal_title(base) or ("가처분" in base and "인용" in base)


_TENTATIVE_MARKERS: tuple[str, ...] = ("우려", "여부", "예고", "미진행", "제외")
_NOT_AN_ACTION_MARKERS: tuple[str, ...] = ("해외", "이전상장", "의안상정", "자회사", "종속회사")


def _halt_kind(base: str) -> MarketActionKind | None:
    """Trading halt or resumption carried by a tentative notice; never a delisting or designation."""
    if ("매매거래정지" in base and "해제" in base) or "거래재개" in base:
        return MarketActionKind.TRADING_RESUMED
    if "매매거래정지" in base:
        return MarketActionKind.TRADING_HALTED
    return None


def classify_market_action_title(report_nm: str) -> MarketActionKind | None:
    """Map an exchange disclosure title to a market action, or None for unrelated titles.

    Only a fixed vocabulary is recognized; titles that merely mention a keyword inside another action
    (for example a company's own review-reason disclosure) are not actions. Corrections (``[기재정정]``)
    map like their base title. Withdrawals (``공시번복``, ``취소``) of a delisting decision map to None
    and are handled by the builder as a cancellation, except ``…취소에 따른 정리매매 재개`` notices,
    which announce that a reversed court order lets liquidation trading resume.

    A combined ``매매거래정지 및 정지해제`` notice announces a halt together with its release
    condition; the release is not effective at announcement, so it maps to a halt.

    Args:
        report_nm: Raw DART disclosure title.

    Returns:
        The mapped kind, or None when the title is not an exchange market action.
    """
    base = _base_title(report_nm)
    if not base:
        return None
    # `…가처분 결정 취소에 따른 정리매매 재개`는 법원 결정이 뒤집혀 상장폐지 절차가 다시 진행되는 통지다.
    # 제목의 `취소`는 상장폐지 결정의 철회가 아니므로 철회 판정보다 먼저 정리매매로 분류한다.
    if _is_liquidation_resumption_title(base):
        return MarketActionKind.LIQUIDATION_TRADING
    if _is_withdrawal_title(base):
        return None
    # 해외증권시장(ADR·GDR 등) 상장폐지, 코스닥 이전상장, 주총 안건 상정, 자회사 공시, 가처분 신청 자체는 국내 거래를 막는 조치가 아니다.
    if any(marker in base for marker in _NOT_AN_ACTION_MARKERS) or ("가처분" in base and "정리매매" not in base):
        return None
    if "정리매매" in base:
        return MarketActionKind.LIQUIDATION_TRADING
    normalized = re.sub(r"\s+", "", base)
    if "매매거래정지및정지해제" in normalized:
        return MarketActionKind.TRADING_HALTED
    # 거래소 안내 중 '우려', '여부 결정 안내', '예고', '미진행', '제외'는 확정된 조치가 아니다.
    # '상장폐지 관련'(상장폐지 사유 발생)도 이의신청·개선기간으로 번복될 수 있어 차단 사유로 쓰지 않는다.
    # 그 기간에는 매매거래정지가 걸리므로 체결 단계의 거래정지 거부가 이미 매수를 막는다.
    if any(marker in base for marker in _TENTATIVE_MARKERS):
        return _halt_kind(base)
    if "상장폐지" in base and "결정" in base:
        return MarketActionKind.DELISTING_DECIDED
    # `관리종목지정사유일부해제`·`…사유추가및일부해제`는 지정 사유 중 일부만 해소된 것이라 관리종목 지위가 유지된다.
    if ("관리종목" in base or "투자주의환기종목" in base) and "해제" in base and "일부해제" not in base:
        return MarketActionKind.ADMINISTRATIVE_RELEASED
    if ("관리종목" in base or "투자주의환기종목" in base) and "지정" in base and "사유" not in base:
        return MarketActionKind.ADMINISTRATIVE_DESIGNATED
    if ("매매거래정지" in base and "해제" in base) or "거래재개" in base:
        return MarketActionKind.TRADING_RESUMED
    if "매매거래정지" in base:
        return MarketActionKind.TRADING_HALTED
    return None


def disclosure_source_digest(catalog: ReceiptCatalog) -> str:
    """Stable digest of every retained disclosure row the builder consumes."""
    rows = [
        "\0".join((record.corp_code, record.rcept_no, record.rcept_dt.isoformat(), record.report_nm))
        for record in iter_disclosure_records(catalog)
    ]
    return dataset_digest(rows)


def daily_flags_source_digest(catalog: ReceiptCatalog, calendar: SessionCalendar) -> str:
    """Stable digest of the daily-market Bronze pages the flag reader consumes."""
    keys = {session.astimezone(KRX_TZ).date().isoformat() for session in calendar.sessions}
    entries = catalog.latest(source=KRX_DAILY_MARKET_SOURCE, natural_keys=keys)
    return dataset_digest([entries[key].content_hash for key in sorted(entries)
                           if entries[key].status is EvidenceStatus.SUCCESS])


def corp_bridge_digest(bridge: Mapping[str, str]) -> str:
    """Stable digest of the corp-code mapping the builder resolves tickers with."""
    return dataset_digest([f"{corp}\0{ticker}" for corp, ticker in sorted(bridge.items())])


def market_actions_dataset_inputs(
    *, bronze_disclosures: str, corp_code_bridge: str, bronze_daily: str, bronze_kind: str
) -> dict[str, str]:
    """Dataset inputs for the market-actions identity."""
    return {
        "bronze_disclosures": bronze_disclosures,
        "corp_code_bridge": corp_code_bridge,
        "bronze_daily": bronze_daily,
        "bronze_kind": bronze_kind,
    }


def _resolve_available_at(announced_on: date, *, index: SessionIndex) -> datetime:
    """Return the open of the first session after the announcement date."""
    position = index.count_on_or_before_date(announced_on)
    if position >= len(index.sessions):
        raise PITDataError(f"no certified session open after announcement date {announced_on.isoformat()}")
    return index.sessions[position]


def _load_daily_flag_rows(
    catalog: ReceiptCatalog, calendar: SessionCalendar, *, flag_cache: Path | None = None
) -> dict[date, dict[str, bool]]:
    """Map each covered session to ``{ticker: flagged}`` from raw daily pages.

    Only the ``SECT_TP_NM`` administrative flag values are interpreted; prices,
    volumes and limits are never read here. When ``flag_cache`` is given,
    sessions whose cached ``source_hash`` matches the catalog are served from
    the cache without reading any payload; missing or mismatching sessions are
    parsed and the cache is atomically rewritten.
    """
    sessions = [session.astimezone(KRX_TZ).date() for session in calendar.sessions]
    entries = catalog.latest(
        source=KRX_DAILY_MARKET_SOURCE, natural_keys={day.isoformat() for day in sessions}
    )
    cached: dict[date, tuple[str, dict[str, bool]]] = {}
    if flag_cache is not None:
        cached = _read_flag_cache(flag_cache)
    by_session: dict[date, dict[str, bool]] = {}
    dirty = False
    for day in sessions:
        entry = entries.get(day.isoformat())
        if entry is None or entry.status is not EvidenceStatus.SUCCESS:
            continue
        hit = cached.get(day)
        if hit is not None and hit[0] == entry.content_hash:
            by_session[day] = hit[1]
            continue
        dirty = True
        try:
            raw = read_payload(Path(entry.payload_path))
        except (OSError, PITDataError) as exc:
            raise PITDataError(f"KRX daily market payload is unreadable for {day}") from exc
        if hashlib.sha256(raw).hexdigest() != entry.content_hash:
            raise PITDataError(f"KRX daily market hash mismatch for {day}")
        try:
            payload = json.loads(raw)
        except ValueError as exc:
            raise PITDataError(f"invalid KRX daily market JSON for {day}") from exc
        if not isinstance(payload, dict):
            raise PITDataError(f"invalid KRX daily market root for {day}")
        records = payload.get("records")
        if not isinstance(records, list):
            raise PITDataError(f"KRX daily market records must be a list for {day}")
        flags: dict[str, bool] = {}
        for record in records:
            if not isinstance(record, dict):
                raise PITDataError(f"KRX daily market record must be an object for {day}")
            # 일별 시세 페이지는 시기에 따라 ISU_SRT_CD 없이 6자리 ISU_CD만 싣는다(daily_market_silver와 같은 규칙).
            ticker = str(record.get("ISU_SRT_CD") or record.get("ISU_CD") or "").strip()
            if not ticker:
                continue
            flagged = str(record.get("SECT_TP_NM") or "").strip() in _ADMIN_FLAG_VALUES
            flags[ticker] = flags.get(ticker, False) or flagged
        by_session[day] = flags
    if flag_cache is not None and (dirty or set(cached) != set(by_session) or not Path(flag_cache).is_file()):
        _write_flag_cache(
            flag_cache,
            {
                day: (entries[day.isoformat()].content_hash, flags)
                for day, flags in by_session.items()
            },
        )
    return by_session


def _read_flag_cache(path: Path) -> dict[date, tuple[str, dict[str, bool]]]:
    """Cached per-session flags; empty when missing, unreadable or inconsistent."""
    try:
        frame = pl.read_parquet(path)
    except Exception:
        return {}
    if not {"session", "source_hash", "ticker", "flagged"}.issubset(set(frame.columns)):
        return {}
    if frame.height == 0:
        return {}
    frame = frame.select(["session", "source_hash", "ticker", "flagged"])
    session_dtype = frame["session"].dtype
    if frame["session"].null_count() > 0 or (
        session_dtype.base_type() not in (pl.Date, pl.Datetime)
    ):
        return {}
    if frame["source_hash"].null_count() > 0 or frame["source_hash"].dtype != pl.String:
        return {}
    if bool((frame["source_hash"].str.len_bytes() == 0).any()):
        return {}
    stats = frame.group_by("session").agg(
        pl.col("source_hash").n_unique().alias("_nhash"),
        pl.col("source_hash").first().alias("_shash"),
        pl.col("ticker").is_null().any().alias("_covered"),
    )
    if bool((stats["_nhash"] > 1).any()):
        return {}
    covered_rows = stats.filter(pl.col("_covered"))
    if covered_rows.height == 0:
        return {}
    hash_map = dict(zip(covered_rows["session"].to_list(), covered_rows["_shash"].to_list(), strict=True))
    cached: dict[date, tuple[str, dict[str, bool]]] = {
        session: (str(source), {}) for session, source in hash_map.items()
    }
    data = frame.filter(pl.col("ticker").is_not_null())
    if data.height == 0:
        return cached
    for part in data.partition_by("session", maintain_order=True):
        session = part["session"][0]
        bucket = cached.get(session)
        if bucket is None:
            continue
        target = bucket[1]
        for ticker, flagged in zip(part["ticker"].to_list(), part["flagged"].to_list(), strict=True):
            key = sys.intern(str(ticker))
            target[key] = target.get(key, False) or bool(flagged)
    return cached


def _write_flag_cache(path: Path, flags: dict[date, tuple[str, dict[str, bool]]]) -> None:
    """Atomically rewrite the per-session flag cache; raises PITDataError when unwritable."""
    target = Path(path)
    frames: list[pl.DataFrame] = []
    for session in sorted(flags):
        source_hash, tickers = flags[session]
        keys = sorted(tickers)
        n = len(keys) + 1
        session_col = pl.repeat(session, n, dtype=pl.Date, eager=True).alias("session")
        source_col = pl.repeat(source_hash, n, dtype=pl.String, eager=True).alias("source_hash")
        ticker_col = pl.Series("ticker", [None, *keys], dtype=pl.String)
        flagged_col = pl.Series("flagged", [False, *(bool(tickers[key]) for key in keys)], dtype=pl.Boolean)
        frames.append(pl.DataFrame([session_col, source_col, ticker_col, flagged_col]))
    frame = (
        pl.concat(frames, how="vertical", rechunk=True)
        if frames
        else pl.DataFrame(
            [],
            schema={"session": pl.Date, "source_hash": pl.String, "ticker": pl.String, "flagged": pl.Boolean},
        )
    )
    fd = -1
    tmp_name = ""
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
        os.close(fd)
        frame.write_parquet(tmp_name)
        os.rename(tmp_name, target)
    except (OSError, ValueError) as exc:
        with contextlib.suppress(OSError):
            os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise PITDataError(f"daily flag cache cannot be written: {target}") from exc


def _resolve_kind_available_at(disclosed_at: datetime, *, index: SessionIndex) -> datetime:
    """Return the open of the first certified session strictly after ``disclosed_at``."""
    moment = disclosed_at if disclosed_at.tzinfo is not None else disclosed_at.replace(tzinfo=KRX_TZ)
    position = index.count_on_or_before_instant(moment)
    if position >= len(index.sessions):
        raise PITDataError(f"no certified session open after KIND notice at {disclosed_at.isoformat()}")
    return index.sessions[position]


_KOSDAQ_DESK = "코스닥시장본부"


def _is_kosdaq_administrative_release(notice_submitter: str, kind: MarketActionKind | None) -> bool:
    """Whether a KIND release must be ignored because the daily flag is the authority for KOSDAQ.

    KOSDAQ names announce one ``관리종목 해제(…사유 해소)`` per resolved designation cause and stay
    designated until the last one clears (measured: 92 of 329 KIND releases on flagged tickers had no
    flag release within five days), so the title cannot say whether the status ended. The daily
    ``SECT_TP_NM`` flag records the actual status, hence it alone releases a KOSDAQ name.
    """
    return kind is MarketActionKind.ADMINISTRATIVE_RELEASED and notice_submitter == _KOSDAQ_DESK


def _kind_ticker_present(
    ticker: str, announced_on: date, *, covered_days: list[date], flag_pages: dict[date, dict[str, bool]]
) -> bool:
    """Whether ``ticker`` is listed on the latest covered daily page on or before ``announced_on``."""
    latest: date | None = None
    for day in covered_days:
        if day <= announced_on:
            latest = day
        else:
            break
    if latest is None:
        return False
    return ticker in flag_pages.get(latest, {})


def materialize_market_actions(
    *,
    catalog: ReceiptCatalog,
    silver_root: Path,
    calendar: SessionCalendar,
    bridge: Mapping[str, str],
    kind_keywords: Sequence[str],
    kind_coverage_start: date,
    kind_max_stale_sessions: int,
    flag_cache: Path | None = None,
) -> Path:
    """Publish ``market_actions_<hash16>`` from three point-in-time channels: DART exchange
    notices (date precision), KIND exchange notices and forms (minute precision), and KOSDAQ
    daily administrative flags. KIND fills KOSPI notices DART does not carry. Per-session
    admin flags may be served from the cache file at flag_cache.

    Columns: ``instrument_id``, ``ticker``, ``kind``, ``source`` (``"dart"``, ``"kind"``,
    ``"krx_flag"``), ``rcept_no``, ``announced_on`` (KST date), ``available_at`` (open of the
    first session after the announcement), ``effective_start`` and ``effective_end`` (sessions,
    when the notice states a period, else null), ``policy_version``.

    Args:
        catalog: Bronze receipt catalog holding disclosure rows and daily pages.
        silver_root: Silver layer receiving the dataset.
        calendar: Certified session opens bounding availability.
        bridge: Corp-code to ticker mapping; unknown codes are counted and skipped.
        kind_keywords: KIND title keywords whose quarterly coverage must be complete; an empty
            sequence declares that no KIND channel is consumed.
        kind_coverage_start: First day of the KIND collection windows (the scope's evidence
            start). Window keys are anchored here exactly as the collector anchors them, so the
            coverage check addresses the same receipts the collector wrote.
        kind_max_stale_sessions: Observed sessions KIND evidence may lag the horizon.
        flag_cache: Optional Parquet cache of per-session admin flags; sessions whose cached
            source matches the catalog are served without reading payloads.

    Returns:
        The published dataset directory.

    Raises:
        PITDataError: a KIND coverage gap, KIND evidence staler than the budget, a missing
            KIND form body, or no certified session opens after an announcement date.
    """
    if len(calendar.sessions) < 2:
        raise PITDataError("market actions require at least two certified sessions")
    index = SessionIndex.from_calendar(calendar)
    flag_pages = _load_daily_flag_rows(catalog, calendar, flag_cache=flag_cache)
    covered_days = sorted(flag_pages)
    kind_through: date | None = None
    kind_stale = 0
    if kind_keywords:
        if not covered_days:
            raise PITDataError("KIND coverage needs at least one daily-market page to anchor its horizon")
        horizon = covered_days[-1]
        kind_through = kind_covered_through(catalog, keywords=kind_keywords)
        if kind_through is None:
            raise PITDataError("no complete KIND search window for every keyword")
        require_kind_coverage(
            catalog,
            keywords=kind_keywords,
            start=kind_coverage_start,
            through=min(kind_through, horizon),
        )
        kind_stale = sum(1 for day in covered_days if day > kind_through)
        if kind_stale > kind_max_stale_sessions:
            raise PITDataError(
                f"KIND evidence is stale: covered through {kind_through.isoformat()}, "
                f"{kind_stale} observed sessions beyond coverage exceeds budget {kind_max_stale_sessions}"
            )
    rows: list[dict[str, Any]] = []
    unmapped_rows = 0
    for record in iter_disclosure_records(catalog):
        base = _base_title(record.report_nm)
        kind = classify_market_action_title(record.report_nm)
        cancellation = kind is None and _is_delisting_cancellation_title(base)
        if kind is None and not cancellation:
            continue
        ticker = bridge.get(record.corp_code)
        if ticker is None:
            unmapped_rows += 1
            continue
        rows.append(
            {
                "instrument_id": f"KRX:{ticker}",
                "ticker": ticker,
                "kind": (
                    kind.value if kind is not None else MarketActionKind.DELISTING_DECIDED.value
                ),
                "source": "dart",
                "rcept_no": record.rcept_no,
                "announced_on": record.rcept_dt,
                "available_at": _resolve_available_at(record.rcept_dt, index=index),
                "effective_start": None,
                "effective_end": None,
                "cancellation": cancellation,
                "policy_version": REVISION,
            }
        )
    designations = 0
    releases = 0
    flagged_before: dict[str, bool] = {}
    kind_actions = 0
    kind_cancellations = 0
    kind_unresolved_rows = 0
    kind_other_share_class = 0
    kind_kosdaq_release_ignored = 0
    for notice in iter_kind_notices(catalog):
        if not notice.submitter.endswith("시장본부") or not notice.company_code:
            continue
        announced_on = notice.disclosed_at.astimezone(KRX_TZ).date()
        available_at = _resolve_kind_available_at(notice.disclosed_at, index=index)
        rcept_no = f"KIND-{notice.acptno}"
        normalized = normalize_kind_title(notice.title)
        if normalized == "상장폐지":
            body = read_kind_document(catalog, notice.acptno)
            if body is None:
                raise PITDataError(f"KIND delisting notice {notice.acptno} has no stored body")
            delisting_form = parse_kind_delisting_form(body)
            # 가처분 취소 등으로 양식이 재게시되면 옛 정리매매·상장폐지 일정이 그대로 실려 온다.
            # 이미 지난 종료일은 공시 시점에 알려진 미래 정보가 아니므로 기간을 버리고 종료일 없는 결정으로 본다.
            stale = (
                delisting_form.delisting_date is not None and delisting_form.delisting_date <= announced_on
            )
            effective_start = None if stale else delisting_form.liquidation_start
            effective_end = None if stale else delisting_form.delisting_date
            for ticker in delisting_form.tickers:
                if not _kind_ticker_present(
                    ticker, announced_on, covered_days=covered_days, flag_pages=flag_pages
                ):
                    kind_unresolved_rows += 1
                    continue
                rows.append(
                    {
                        "instrument_id": f"KRX:{ticker}",
                        "ticker": ticker,
                        "kind": MarketActionKind.DELISTING_DECIDED.value,
                        "source": "kind",
                        "rcept_no": rcept_no,
                        "announced_on": announced_on,
                        "available_at": available_at,
                        "effective_start": effective_start,
                        "effective_end": effective_end,
                        "cancellation": False,
                        "policy_version": REVISION,
                    }
                )
                kind_actions += 1
            continue
        if normalized in ("관리종목지정", "관리종목지정해제"):
            body = read_kind_document(catalog, notice.acptno)
            if body is None:
                raise PITDataError(f"KIND administrative notice {notice.acptno} has no stored body")
            admin_form = parse_kind_administrative_form(body)
            release_kind = (
                MarketActionKind.ADMINISTRATIVE_RELEASED if normalized == "관리종목지정해제" else None
            )
            if _is_kosdaq_administrative_release(notice.submitter, release_kind):
                kind_kosdaq_release_ignored += 1
                continue
            if not admin_form.is_common:
                kind_other_share_class += 1
                continue
            ticker = f"{notice.company_code}0"
            if not _kind_ticker_present(
                ticker, announced_on, covered_days=covered_days, flag_pages=flag_pages
            ):
                kind_unresolved_rows += 1
                continue
            rows.append(
                {
                    "instrument_id": f"KRX:{ticker}",
                    "ticker": ticker,
                    "kind": (
                        MarketActionKind.ADMINISTRATIVE_DESIGNATED.value
                        if normalized == "관리종목지정"
                        else MarketActionKind.ADMINISTRATIVE_RELEASED.value
                    ),
                    "source": "kind",
                    "rcept_no": rcept_no,
                    "announced_on": announced_on,
                    "available_at": available_at,
                    "effective_start": admin_form.effective_on,
                    "effective_end": None,
                    "cancellation": False,
                    "policy_version": REVISION,
                }
            )
            kind_actions += 1
            continue
        base = _base_title(notice.title)
        kind = classify_market_action_title(notice.title)
        cancellation = kind is None and _is_delisting_cancellation_title(base)
        if kind is None and not cancellation:
            continue
        if _is_kosdaq_administrative_release(notice.submitter, kind):
            kind_kosdaq_release_ignored += 1
            continue
        ticker = f"{notice.company_code}0"
        if not _kind_ticker_present(
            ticker, announced_on, covered_days=covered_days, flag_pages=flag_pages
        ):
            kind_unresolved_rows += 1
            continue
        rows.append(
            {
                "instrument_id": f"KRX:{ticker}",
                "ticker": ticker,
                "kind": (
                    kind.value if kind is not None else MarketActionKind.DELISTING_DECIDED.value
                ),
                "source": "kind",
                "rcept_no": rcept_no,
                "announced_on": announced_on,
                "available_at": available_at,
                "effective_start": None,
                "effective_end": None,
                "cancellation": cancellation,
                "policy_version": REVISION,
            }
        )
        if cancellation:
            kind_cancellations += 1
        else:
            kind_actions += 1
    for day in sorted(flag_pages):
        for ticker in sorted(flag_pages[day]):
            flagged = flag_pages[day][ticker]
            was_flagged = flagged_before.get(f"KRX:{ticker}", False)
            if flagged and not was_flagged:
                rows.append(
                    {
                        "instrument_id": f"KRX:{ticker}",
                        "ticker": ticker,
                        "kind": MarketActionKind.ADMINISTRATIVE_DESIGNATED.value,
                        "source": "krx_flag",
                        "rcept_no": f"KRX-SECT-{ticker}-{day.isoformat()}",
                        "announced_on": day,
                        "available_at": _resolve_available_at(day, index=index),
                        "effective_start": day,
                        "effective_end": None,
                        "cancellation": False,
                        "policy_version": REVISION,
                    }
                )
                designations += 1
            elif was_flagged and not flagged:
                rows.append(
                    {
                        "instrument_id": f"KRX:{ticker}",
                        "ticker": ticker,
                        "kind": MarketActionKind.ADMINISTRATIVE_RELEASED.value,
                        "source": "krx_flag",
                        "rcept_no": f"KRX-SECT-{ticker}-{day.isoformat()}",
                        "announced_on": day,
                        "available_at": _resolve_available_at(day, index=index),
                        "effective_start": day,
                        "effective_end": None,
                        "cancellation": False,
                        "policy_version": REVISION,
                    }
                )
                releases += 1
            flagged_before[f"KRX:{ticker}"] = flagged
    rows.sort(key=lambda row: (str(row["announced_on"]), str(row["rcept_no"]), str(row["kind"])))
    frame = (
        pl.DataFrame(rows, schema=_SCHEMA).sort(["announced_on", "rcept_no"])
        if rows
        else pl.DataFrame([], schema=_SCHEMA)
    )
    identity = DatasetIdentity(
        kind="market_actions",
        layer=DatasetLayer.SILVER,
        policy_version=REVISION,
        inputs=market_actions_dataset_inputs(
            bronze_disclosures=disclosure_source_digest(catalog),
            corp_code_bridge=corp_bridge_digest(bridge),
            bronze_daily=daily_flags_source_digest(catalog, calendar),
            bronze_kind=kind_source_digest(catalog),
        ),
        params={
            "calendar_digest": hashlib.sha256(
                "\n".join(session.astimezone(KRX_TZ).isoformat() for session in calendar.sessions).encode(
                    "utf-8"
                )
            ).hexdigest(),
        },
    )
    details: dict[str, object] = {
        "actions": sum(1 for row in rows if not row["cancellation"]),
        "cancellations": sum(1 for row in rows if row["cancellation"]),
        "administrative_designations": designations,
        "administrative_releases": releases,
        "unmapped_rows": unmapped_rows,
        "kind_actions": kind_actions,
        "kind_cancellations": kind_cancellations,
        "kind_unresolved_rows": kind_unresolved_rows,
        "kind_other_share_class": kind_other_share_class,
        "kind_kosdaq_release_ignored": kind_kosdaq_release_ignored,
    }
    if kind_through is not None:
        details["kind_covered_through"] = kind_through.isoformat()
        details["kind_stale_sessions"] = kind_stale
    published = publish_dataset(
        layer_root=Path(silver_root),
        identity=identity,
        partitions={"part-00000.parquet": frame},
        details=details,
    )
    _LOG.info(
        "[DATA] stage=market_actions actions=%d cancellations=%d kind_actions=%d "
        "kind_cancellations=%d kind_unresolved_rows=%d kind_other_share_class=%d "
        "kind_kosdaq_release_ignored=%d",
        sum(1 for row in rows if not row["cancellation"]),
        sum(1 for row in rows if row["cancellation"]),
        kind_actions,
        kind_cancellations,
        kind_unresolved_rows,
        kind_other_share_class,
        kind_kosdaq_release_ignored,
    )
    return published.path
