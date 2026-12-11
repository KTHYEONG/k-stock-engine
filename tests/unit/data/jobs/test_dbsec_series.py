"""DB series chart job invariants: five calls per pending session, all-or-nothing session payloads."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

from src.data.receipt_catalog import EvidenceStatus

SCOPE_CONFIG = Path("config/research/kr_swing_2019_v1.toml")
POLICY_PATH = Path("config/data/broker_seal.toml")
SESSION = date(2026, 1, 5)
CODES = (("3001", "U"), ("2203", "U"), ("251340", "J"), ("114800", "J"), ("153130", "J"))


def _runtime(tmp_path: Path):  # type: ignore[no-untyped-def]
    from src.data.runtime import load_data_runtime

    return load_data_runtime(scope_config=SCOPE_CONFIG, data_root=tmp_path / "data")


def _provider():  # type: ignore[no-untyped-def]
    from src.config import load_provider_policy, load_runtime_config

    return load_provider_policy(load_runtime_config())


def _kst(day: date, hhmm: str) -> datetime:
    from zoneinfo import ZoneInfo

    hour, minute = (int(part) for part in hhmm.split(":"))
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=ZoneInfo("Asia/Seoul")).astimezone(UTC)


def _job():  # type: ignore[no-untyped-def]
    from src.data.broker_seal_eligibility import load_broker_seal_policy
    from src.data.jobs.dbsec_series import DbsecSeriesChartJob

    return DbsecSeriesChartJob(policy=load_broker_seal_policy(POLICY_PATH))


def _row(day: date, price: float = 100.0, market_div: str = "J") -> dict[str, object]:
    row: dict[str, object] = {"Date": day.strftime("%Y%m%d"), "Prpr": price, "Oprc": price, "Hprc": price, "Lprc": price}
    if market_div == "J":
        row["CntgVol"] = 10
    return row


class _SeriesCollector:
    """Scripted CHARTDAY stand-in; ``missing`` codes answer with no row for the session."""

    def __init__(self, *, missing: frozenset[str] = frozenset(), duplicate: frozenset[str] = frozenset()) -> None:
        self._missing = missing
        self._duplicate = duplicate
        self.calls: list[tuple] = []

    def fetch_daily_chart(self, ticker, start, end, *, adjusted, market_div="J"):  # type: ignore[no-untyped-def]
        self.calls.append((ticker, start, end, adjusted, market_div))
        if ticker in self._missing:
            return ()
        rows = [_row(start, market_div=market_div)]
        if ticker in self._duplicate:
            rows.append(_row(start, price=101.0))
        return tuple(rows)

    def health_check(self) -> None:
        return None


def _ctx(runtime, *, collector, now):  # type: ignore[no-untyped-def]
    from src.data.jobs.dbsec import build_dbsec_job_context

    return build_dbsec_job_context(runtime=runtime, provider=_provider(), collector=collector, now=lambda: now)


def _run(job, ctx):  # type: ignore[no-untyped-def]
    from src.data.jobs.runner import run_job

    return run_job(job, ctx, chunk_size=1, max_chunks=None, dry_run=False, emit=lambda _payload: None)


def test_pending_sessions_are_final_and_unit_width_is_five(tmp_path: Path) -> None:
    before_final = _ctx(_runtime(tmp_path), collector=_SeriesCollector(), now=_kst(SESSION, "20:09"))
    after_final = _ctx(_runtime(tmp_path), collector=_SeriesCollector(), now=_kst(SESSION, "20:11"))

    assert SESSION.isoformat() not in {unit.natural_key for unit in _job().pending(before_final)}
    units = _job().pending(after_final)
    assert units[-1].natural_key == SESSION.isoformat()
    assert all(unit.max_requests == len(CODES) for unit in units)


def test_fetch_makes_five_single_day_calls_and_one_complete_payload(tmp_path: Path) -> None:
    from src.data.jobs.runner import JobUnit

    collector = _SeriesCollector()
    ctx = _ctx(_runtime(tmp_path), collector=collector, now=_kst(SESSION, "20:11"))
    unit = JobUnit(source="dbsec_series_chart", natural_key=SESSION.isoformat(),
                   payload={"session": SESSION.isoformat()}, max_requests=5)

    payloads = _job().fetch(ctx, (unit,))

    assert [(call[0], call[4]) for call in collector.calls] == list(CODES)
    assert all(call[1] == call[2] == SESSION and call[3] is False for call in collector.calls)
    assert len(payloads) == 1
    envelope = json.loads(payloads[0].payload)
    assert payloads[0].status is EvidenceStatus.SUCCESS
    assert {row["code"] for row in envelope["rows"]} == {code for code, _ in CODES}
    assert all({"market_div", "Date", "Prpr", "Oprc", "Hprc", "Lprc"} <= set(row) for row in envelope["rows"])
    assert all(("CntgVol" in row) == (row["market_div"] == "J") for row in envelope["rows"])


def test_one_code_without_row_keeps_session_pending(tmp_path: Path) -> None:
    from src.data.jobs.runner import JobUnit

    ctx = _ctx(_runtime(tmp_path), collector=_SeriesCollector(missing=frozenset({"114800"})), now=_kst(SESSION, "20:11"))
    unit = JobUnit(source="dbsec_series_chart", natural_key=SESSION.isoformat(),
                   payload={"session": SESSION.isoformat()}, max_requests=5)

    assert list(_job().fetch(ctx, (unit,))) == []


def test_duplicate_code_rows_keep_session_pending(tmp_path: Path) -> None:
    from src.data.jobs.runner import JobUnit

    ctx = _ctx(_runtime(tmp_path), collector=_SeriesCollector(duplicate=frozenset({"3001"})), now=_kst(SESSION, "20:11"))
    unit = JobUnit(source="dbsec_series_chart", natural_key=SESSION.isoformat(),
                   payload={"session": SESSION.isoformat()}, max_requests=5)

    assert list(_job().fetch(ctx, (unit,))) == []


def test_run_publishes_success_receipt_only_for_complete_session(tmp_path: Path) -> None:
    from src.data.receipt_catalog import ReceiptCatalog

    runtime = _runtime(tmp_path)
    collector = _SeriesCollector(missing=frozenset({"153130"}))
    report = _run(_job(), _ctx(runtime, collector=collector, now=_kst(SESSION, "20:11")))
    catalog = ReceiptCatalog(runtime.workspace.bronze_root / "catalog")

    assert report.pending_left >= 1
    assert catalog.latest(source="dbsec_series_chart", natural_keys={SESSION.isoformat()}) == {}


def test_pending_is_empty_without_final_sessions(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import src.data.jobs.dbsec_series as series_module

    monkeypatch.setattr(series_module, "dbsec_final_sessions", lambda **_: ())
    ctx = _ctx(_runtime(tmp_path), collector=_SeriesCollector(), now=_kst(SESSION, "20:11"))

    assert list(_job().pending(ctx)) == []


def test_unknown_series_job_name_is_rejected() -> None:
    import pytest

    from src.core.pit import PITDataError
    from src.data.jobs.dbsec_series import resolve_dbsec_series_job

    assert resolve_dbsec_series_job("dbsec_series_chart").name == "dbsec_series_chart"
    with pytest.raises(PITDataError, match="unknown DB series job"):
        resolve_dbsec_series_job("dbsec_missing")


def test_etf_row_without_volume_keeps_session_pending_and_logs_reason(tmp_path: Path, caplog) -> None:  # type: ignore[no-untyped-def]
    import logging

    from src.data.jobs.runner import JobUnit

    class _NoVolume(_SeriesCollector):
        def fetch_daily_chart(self, ticker, start, end, *, adjusted, market_div="J"):  # type: ignore[no-untyped-def]
            rows = super().fetch_daily_chart(ticker, start, end, adjusted=adjusted, market_div=market_div)
            return tuple({k: v for k, v in row.items() if k != "CntgVol"} for row in rows)

    ctx = _ctx(_runtime(tmp_path), collector=_NoVolume(), now=_kst(SESSION, "20:11"))
    unit = JobUnit(source="dbsec_series_chart", natural_key=SESSION.isoformat(),
                   payload={"session": SESSION.isoformat()}, max_requests=5)

    with caplog.at_level(logging.WARNING):
        assert list(_job().fetch(ctx, (unit,))) == []
    assert "status=incomplete" in caplog.text
    assert "code=251340" in caplog.text
    assert "missing=CntgVol" in caplog.text
