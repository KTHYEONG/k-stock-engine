"""LS evening evidence job invariants: today-only planning, master-gated quotes, batched raw envelopes."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from src.core.pit import PITDataError

SCOPE_CONFIG = Path("config/research/kr_swing_2019_v1.toml")
SESSION = date(2026, 1, 5)
HEDGE_ETF = "251340"
NON_SERIES_ETF = "069500"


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


class _LsQuoteCollector:
    """Scripted stand-in for the LsClient surface the jobs use."""

    def __init__(self, *, master=(), fail_batch: int | None = None):  # type: ignore[no-untyped-def]
        self._master = [dict(row) for row in master]
        self._fail_batch = fail_batch
        self.calls: list[tuple] = []
        self.health_checks = 0

    def inquire_stock_master(self):  # type: ignore[no-untyped-def]
        self.calls.append(("master",))
        return tuple(dict(row) for row in self._master)

    def inquire_multi_quote(self, tickers):  # type: ignore[no-untyped-def]
        from src.integrations.errors import ProviderRetryableError

        batch_index = sum(1 for call in self.calls if call[0] == "quote")
        self.calls.append(("quote", tuple(tickers)))
        if self._fail_batch == batch_index:
            raise ProviderRetryableError("LS t8407 throttled", provider="LS", endpoint="/stock/market-data")
        return tuple(
            {"shcode": ticker, "volume": "1000", "value": "5000", "price": "10100", "high": "10200", "low": "9900"}
            for ticker in tickers
        )

    def health_check(self) -> None:
        self.health_checks += 1


def _master_row(code: str, *, gubun: str = "1", etfgubun: str = "0"):  # type: ignore[no-untyped-def]
    return {
        "hname": f"name-{code}",
        "shcode": code,
        "expcode": f"KR7{code}0000",
        "etfgubun": etfgubun,
        "recprice": "10000",
        "gubun": gubun,
    }


def _ctx(runtime, *, collector=None, now=None):  # type: ignore[no-untyped-def]
    from src.data.jobs.ls_quotes import build_ls_quote_job_context

    return build_ls_quote_job_context(
        runtime=runtime, provider=_provider(), collector=collector, now=now
    )


def _run(spec, ctx, *, chunk_size: int = 1):  # type: ignore[no-untyped-def]
    from src.data.jobs.runner import run_job

    emitted: list[dict] = []
    report = run_job(spec, ctx, chunk_size=chunk_size, max_chunks=None, dry_run=False, emit=emitted.append)
    return report


def _persist_master(ctx, collector):  # type: ignore[no-untyped-def]
    from src.data.jobs.ls_quotes import LsQuoteMasterJob

    report = _run(LsQuoteMasterJob(), ctx)
    assert report.status == "complete"
    assert collector.calls[-1] == ("master",)


def _envelope(payload):  # type: ignore[no-untyped-def]
    return json.loads(payload.payload)


def test_pending_only_today_after_final_time(tmp_path: Path) -> None:
    from src.data.jobs.ls_quotes import LsQuoteMasterJob

    collector = _LsQuoteCollector(master=[_master_row("005930")])
    before = _ctx(_runtime(tmp_path), collector=collector, now=lambda: _kst(SESSION, "18:09"))
    after = _ctx(_runtime(tmp_path), collector=collector, now=lambda: _kst(SESSION, "18:11"))
    next_day = _ctx(_runtime(tmp_path), collector=collector, now=lambda: _kst(date(2026, 1, 6), "18:11"))

    assert LsQuoteMasterJob().pending(before) == ()
    units = LsQuoteMasterJob().pending(after)
    assert [unit.natural_key for unit in units] == [SESSION.isoformat()]
    assert all(unit.natural_key != SESSION.isoformat() for unit in LsQuoteMasterJob().pending(next_day))


def test_master_unit_is_not_planned_after_answered(tmp_path: Path) -> None:
    from src.data.jobs.ls_quotes import LsQuoteMasterJob

    collector = _LsQuoteCollector(master=[_master_row("005930")])
    ctx = _ctx(_runtime(tmp_path), collector=collector, now=lambda: _kst(SESSION, "18:11"))
    _persist_master(ctx, collector)

    assert LsQuoteMasterJob().pending(ctx) == ()


def test_daily_quote_waits_for_master(tmp_path: Path) -> None:
    from src.data.jobs.ls_quotes import LsDailyQuoteJob

    collector = _LsQuoteCollector(master=[_master_row("005930")])
    ctx = _ctx(_runtime(tmp_path), collector=collector, now=lambda: _kst(SESSION, "18:11"))

    assert LsDailyQuoteJob().pending(ctx) == ()

    _persist_master(ctx, collector)
    assert len(LsDailyQuoteJob().pending(ctx)) == 1


def test_ticker_set_excludes_etf_but_keeps_series_etfs(tmp_path: Path) -> None:
    from src.data.jobs.ls_quotes import LsDailyQuoteJob, LsQuoteMasterJob

    master = [
        _master_row("005930"),
        _master_row(HEDGE_ETF, etfgubun="1"),
        _master_row(NON_SERIES_ETF, etfgubun="1"),
    ]
    collector = _LsQuoteCollector(master=master)
    ctx = _ctx(_runtime(tmp_path), collector=collector, now=lambda: _kst(SESSION, "18:11"))
    _run(LsQuoteMasterJob(), ctx)

    units = LsDailyQuoteJob().pending(ctx)
    assert units[0].max_requests == 1
    _run(LsDailyQuoteJob(), ctx)

    quoted = [ticker for call in collector.calls if call[0] == "quote" for ticker in call[1]]
    assert HEDGE_ETF in quoted
    assert "005930" in quoted
    assert NON_SERIES_ETF not in quoted


def test_batches_of_policy_size(tmp_path: Path) -> None:
    from src.data.jobs.ls_quotes import LsDailyQuoteJob, LsQuoteMasterJob

    codes = [f"{index:06d}" for index in range(1, 102)]
    collector = _LsQuoteCollector(master=[_master_row(code) for code in codes])
    ctx = _ctx(_runtime(tmp_path), collector=collector, now=lambda: _kst(SESSION, "18:11"))
    _run(LsQuoteMasterJob(), ctx)

    units = LsDailyQuoteJob().pending(ctx)
    assert units[0].max_requests == 3

    payloads = LsDailyQuoteJob().fetch(ctx, units)

    quote_calls = [call[1] for call in collector.calls if call[0] == "quote"]
    assert [len(batch) for batch in quote_calls] == [50, 50, 1]
    assert len(payloads) == 1
    document = _envelope(payloads[0])
    assert len(document["rows"]) == 101
    assert document["query"]["batches"] == "3"
    assert document["endpoint"] == "t8407"


def test_batch_failure_leaves_unit_unanswered(tmp_path: Path) -> None:
    from src.data.jobs.ls_quotes import LsDailyQuoteJob, LsQuoteMasterJob
    from src.data.receipt_catalog import ReceiptCatalog

    codes = [f"{index:06d}" for index in range(1, 102)]
    collector = _LsQuoteCollector(master=[_master_row(code) for code in codes], fail_batch=1)
    runtime = _runtime(tmp_path)
    ctx = _ctx(runtime, collector=collector, now=lambda: _kst(SESSION, "18:11"))
    _run(LsQuoteMasterJob(), ctx)

    _run(LsDailyQuoteJob(), ctx)

    catalog = ReceiptCatalog(runtime.workspace.bronze_root / "catalog")
    assert catalog.latest(source="ls_daily_quote", natural_keys={SESSION.isoformat()}) == {}
    assert LsDailyQuoteJob().pending(ctx)


def test_registry_resolves_both_jobs() -> None:
    from src.data.jobs.ls_quotes import resolve_ls_quote_job

    assert resolve_ls_quote_job("ls_quote_master").source == "ls_quote_master"
    assert resolve_ls_quote_job("ls_daily_quote").source == "ls_daily_quote"
    with pytest.raises(Exception, match="unknown LS quote job"):
        resolve_ls_quote_job("ls_unknown")


def test_no_quote_unit_on_non_session_day(tmp_path: Path) -> None:
    from src.data.jobs.ls_quotes import LsQuoteMasterJob

    collector = _LsQuoteCollector(master=[_master_row("005930")])
    saturday = date(2026, 1, 3)
    ctx = _ctx(_runtime(tmp_path), collector=collector, now=lambda: _kst(saturday, "18:11"))

    assert LsQuoteMasterJob().pending(ctx) == ()


def test_daily_quote_not_planned_once_answered(tmp_path: Path) -> None:
    from src.data.jobs.ls_quotes import LsDailyQuoteJob, LsQuoteMasterJob

    collector = _LsQuoteCollector(master=[_master_row("005930")])
    ctx = _ctx(_runtime(tmp_path), collector=collector, now=lambda: _kst(SESSION, "18:11"))
    _run(LsQuoteMasterJob(), ctx)
    _run(LsDailyQuoteJob(), ctx)

    assert LsDailyQuoteJob().pending(ctx) == ()


def test_daily_fetch_requires_master_receipt(tmp_path: Path) -> None:
    from src.data.jobs.runner import JobUnit
    from src.data.jobs.ls_quotes import LsDailyQuoteJob

    collector = _LsQuoteCollector(master=[_master_row("005930")])
    ctx = _ctx(_runtime(tmp_path), collector=collector, now=lambda: _kst(SESSION, "18:11"))
    unit = JobUnit(source="ls_daily_quote", natural_key=SESSION.isoformat(),
                   payload={"session": SESSION.isoformat()}, max_requests=1)

    with pytest.raises(PITDataError, match="requires a SUCCESS master receipt"):
        LsDailyQuoteJob().fetch(ctx, [unit])


def test_empty_quote_result_for_listed_tickers_is_retryable(tmp_path: Path) -> None:
    from src.data.jobs.ls_quotes import LsDailyQuoteJob, LsQuoteMasterJob
    from src.integrations.errors import ProviderRetryableError

    class _SilentQuotes(_LsQuoteCollector):
        def inquire_multi_quote(self, tickers):  # type: ignore[no-untyped-def]
            return ()

    collector = _SilentQuotes(master=[_master_row("005930")])
    ctx = _ctx(_runtime(tmp_path), collector=collector, now=lambda: _kst(SESSION, "18:11"))
    _run(LsQuoteMasterJob(), ctx)
    unit = LsDailyQuoteJob().pending(ctx)[0]

    with pytest.raises(ProviderRetryableError, match="no rows"):
        LsDailyQuoteJob().fetch(ctx, [unit])


def _entry(path: Path, *, content_hash: str):  # type: ignore[no-untyped-def]
    from types import SimpleNamespace

    return SimpleNamespace(payload_path=str(path), content_hash=content_hash, natural_key=SESSION.isoformat())


def test_master_rows_fail_closed_on_bad_payloads(tmp_path: Path) -> None:
    import hashlib
    from types import SimpleNamespace

    from src.data.jobs.ls_quotes import _master_rows

    bronze = tmp_path / "bronze"
    (bronze / "catalog").mkdir(parents=True)

    def _entry(name: str, content: bytes, *, content_hash: str | None = None):  # type: ignore[no-untyped-def]
        path = bronze / name
        if content:
            path.write_bytes(content)
        digest = content_hash or hashlib.sha256(content).hexdigest()
        return SimpleNamespace(payload_path=str(path), content_hash=digest, natural_key=SESSION.isoformat())

    good = b'{"rows": [{"shcode": "005930"}]}'
    assert _master_rows(_entry("good.json", good)) == [{"shcode": "005930"}]

    with pytest.raises(PITDataError, match="missing"):
        _master_rows(_entry("absent.json", b""))
    with pytest.raises(PITDataError, match="hash mismatch"):
        _master_rows(_entry("tampered.json", good, content_hash="0" * 64))
    for index, bad in enumerate((b"{not json", b'{"rows": "x"}')):
        with pytest.raises(PITDataError):
            _master_rows(_entry(f"bad-{index}.json", bad))


PREVIOUS_SESSION = date(2026, 1, 2)


def _persist_master_for(runtime, collector, session: date, rows):  # type: ignore[no-untyped-def]
    from src.data.jobs.ls_quotes import LsQuoteMasterJob

    collector._master = [dict(row) for row in rows]
    ctx = _ctx(runtime, collector=collector, now=lambda: _kst(session, "18:11"))
    assert _run(LsQuoteMasterJob(), ctx).status == "complete"


def test_close_job_due_only_inside_window(tmp_path: Path) -> None:
    from src.data.jobs.ls_quotes import LsCloseQuoteJob

    runtime = _runtime(tmp_path)
    collector = _LsQuoteCollector()
    _persist_master_for(runtime, collector, PREVIOUS_SESSION, [_master_row("005930")])

    def _units(day: date, hhmm: str):  # type: ignore[no-untyped-def]
        return LsCloseQuoteJob().pending(_ctx(runtime, collector=collector, now=lambda: _kst(day, hhmm)))

    assert _units(SESSION, "15:44") == ()
    assert len(_units(SESSION, "15:45")) == 1
    assert len(_units(SESSION, "15:59")) == 1
    assert _units(SESSION, "16:00") == ()
    assert _units(date(2026, 1, 1), "15:50") == ()


def test_close_job_uses_previous_session_master(tmp_path: Path) -> None:
    from src.data.jobs.ls_quotes import LsCloseQuoteJob

    runtime = _runtime(tmp_path)
    collector = _LsQuoteCollector()
    _persist_master_for(runtime, collector, SESSION, [_master_row("000660")])
    ctx = _ctx(runtime, collector=collector, now=lambda: _kst(SESSION, "15:50"))

    assert LsCloseQuoteJob().pending(ctx) == ()

    _persist_master_for(runtime, collector, PREVIOUS_SESSION, [_master_row("005930")])
    units = LsCloseQuoteJob().pending(ctx)
    assert len(units) == 1
    payloads = LsCloseQuoteJob().fetch(ctx, units)

    quoted = [ticker for call in collector.calls if call[0] == "quote" for ticker in call[1]]
    assert quoted == ["005930"]
    document = _envelope(payloads[0])
    assert document["endpoint"] == "t8407"
    assert document["query"]["master_session"] == PREVIOUS_SESSION.isoformat()


def test_close_job_refuses_write_after_window(tmp_path: Path) -> None:
    from src.data.jobs.ls_quotes import LsCloseQuoteJob
    from src.integrations.errors import ProviderRetryableError

    clock = {"now": _kst(SESSION, "15:50")}

    class _SlowQuotes(_LsQuoteCollector):
        def inquire_multi_quote(self, tickers):  # type: ignore[no-untyped-def]
            clock["now"] = _kst(SESSION, "16:00")
            return super().inquire_multi_quote(tickers)

    runtime = _runtime(tmp_path)
    collector = _SlowQuotes()
    _persist_master_for(runtime, collector, PREVIOUS_SESSION, [_master_row("005930")])
    ctx = _ctx(runtime, collector=collector, now=lambda: clock["now"])
    units = LsCloseQuoteJob().pending(ctx)

    with pytest.raises(ProviderRetryableError, match="after its window"):
        LsCloseQuoteJob().fetch(ctx, units)


def test_registry_resolves_close_job() -> None:
    from src.data.jobs.ls_quotes import resolve_ls_quote_job

    assert resolve_ls_quote_job("ls_close_quote").source == "ls_close_quote"
