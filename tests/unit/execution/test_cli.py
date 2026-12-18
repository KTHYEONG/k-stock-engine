"""Execution CLI entry points: auction-open guards and wiring."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pytest

from src.core.time import KRX_TZ


@pytest.fixture(autouse=True)
def fixed_today(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.execution.cli._today", lambda: date(2026, 10, 2))


def test_auction_open_cli_early_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import json as _json
    from datetime import datetime as _datetime

    import src.execution.cli as cli

    code = cli.main(["auction-open", "--decisions-dir", str(tmp_path / "dec"), "--shadow-dir", str(tmp_path / "sh"), "--out", str(tmp_path / "out")])
    assert code == 0
    assert _json.loads(capsys.readouterr().out.strip().splitlines()[-1])["symbols"] == 0

    from src.research.operate import SealedDecision

    sunday = date(2026, 10, 4)
    friday = date(2026, 10, 2)
    chain = (SealedDecision(
        data_session=friday, execution_session=sunday,
        sealed_at=_datetime(2026, 10, 2, 20, 0, tzinfo=KRX_TZ), spec_hash="s", models_id="m",
        inputs={}, targets={}, reference={}, overlay={}, state_digest="d", prev_hash="", hash="",
    ),)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: chain)
    code = cli.main(["auction-open", "--decisions-dir", str(tmp_path / "dec"), "--shadow-dir", str(tmp_path / "sh"), "--out", str(tmp_path / "out")])
    assert code == 0
    assert _json.loads(capsys.readouterr().out.strip().splitlines()[-1])["symbols"] == 0


def test_session_open_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.execution.cli import _session_open

    friday = date(2026, 10, 2)
    instant = _session_open(friday)
    assert instant is not None
    assert (instant.hour, instant.minute) == (9, 0)
    assert _session_open(date(2026, 10, 4)) is None
    monkeypatch.setattr("src.core.krx_calendar.xkrx_calendar_through", lambda day: (_ for _ in ()).throw(ValueError("no calendar")))
    assert _session_open(friday) is None


def test_session_open_honours_verified_csat_override() -> None:
    from src.execution.cli import _session_open

    # exchange_calendars reports 09:00 for the 2026-11-19 CSAT day; KRX opened at 10:00.
    assert _session_open(date(2026, 11, 19)) is None
    before = _session_open(date(2026, 11, 18))
    assert before is not None
    assert (before.hour, before.minute) == (9, 0)


def test_verified_session_open_only_touches_listed_days() -> None:
    from datetime import datetime as _datetime

    from src.core.krx_calendar import KRX_OPEN_OVERRIDES, verified_session_open

    package = _datetime(2026, 11, 19, 9, 0, tzinfo=KRX_TZ)
    shifted = verified_session_open(date(2026, 11, 19), package)
    assert (shifted.hour, shifted.minute, shifted.tzinfo) == (10, 0, KRX_TZ)
    other = _datetime(2026, 11, 20, 9, 0, tzinfo=KRX_TZ)
    assert verified_session_open(date(2026, 11, 20), other) is other
    assert all(day.weekday() < 5 for day in KRX_OPEN_OVERRIDES)


def test_net_holdings_from_fills(tmp_path: Path) -> None:
    import polars as pl

    from src.execution.cli import _net_holdings

    assert _net_holdings(tmp_path) == ()
    root = tmp_path / "official"
    root.mkdir(parents=True)
    pl.DataFrame(
        {"session": [], "decision_session": [], "instrument_id": [], "side": [], "quantity": [], "price": []},
        schema={"session": pl.Date, "decision_session": pl.Date, "instrument_id": pl.String, "side": pl.String, "quantity": pl.Int64, "price": pl.Int64},
    ).write_parquet(root / "fills.parquet")
    assert _net_holdings(tmp_path) == ()
    day = date(2026, 10, 2)
    pl.DataFrame(
        {"session": [day, day, day], "decision_session": [day, day, day],
         "instrument_id": ["KRX:005930", "KRX:005930", "KRX:000660"], "side": ["buy", "sell", "buy"],
         "quantity": [10, 10, 5], "price": [10000, 10000, 10000]},
        schema={"session": pl.Date, "decision_session": pl.Date, "instrument_id": pl.String, "side": pl.String, "quantity": pl.Int64, "price": pl.Int64},
    ).write_parquet(root / "fills.parquet")
    assert _net_holdings(tmp_path) == ("KRX:000660",)


def test_auction_open_live_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import json as _json
    from datetime import datetime as _datetime

    import src.execution.cli as cli
    from src.execution.auction_capture import AuctionRow
    from src.research.operate import SealedDecision

    friday = date(2026, 10, 2)
    thursday = date(2026, 10, 1)
    chain = (SealedDecision(
        data_session=thursday, execution_session=friday,
        sealed_at=_datetime(2026, 10, 1, 20, 0, tzinfo=KRX_TZ), spec_hash="s", models_id="m",
        inputs={}, targets={"KRX:005930": 0.5}, reference={}, overlay={}, state_digest="d", prev_hash="", hash="",
    ),)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: chain)
    monkeypatch.setattr("src.integrations.kis.build_pool_client", lambda policy, admission_class=None: object())
    open_at = _datetime(2026, 10, 2, 9, 0, tzinfo=KRX_TZ)
    rows = (
        AuctionRow(friday, "005930", "expected", open_at, open_at, "{}", "[]"),
        AuctionRow(friday, "005930", "open", open_at, open_at, "{}", "{}"),
    )
    from src.execution.auction_capture import CaptureBatch, CaptureResult

    def fake_capture(client: object, symbols: object, **kwargs: object) -> CaptureResult:
        on_batch = kwargs.get("on_batch")
        from src.execution.auction_capture import AuctionCapturePolicy

        assert isinstance(kwargs.get("policy"), AuctionCapturePolicy)
        from src.integrations.errors import ProviderRetryableError, ProviderTerminalError

        is_transient = kwargs["is_transient"]
        assert is_transient(ProviderRetryableError("SESSION FULL", provider="KIS"))  # type: ignore[operator]
        assert not is_transient(ProviderTerminalError("rejected", provider="KIS"))  # type: ignore[operator]
        result = CaptureResult(rows=rows, failed={}, slots_expected=1, slots_captured=1)
        if on_batch is not None:
            assert callable(on_batch)
            on_batch(CaptureBatch(kind="expected", scheduled_at=open_at, rows=(rows[0],)))  # type: ignore[operator]
            import polars as pl

            path = tmp_path / "out" / "2026-10" / "2026-10-02.parquet"
            assert pl.read_parquet(path).height == 1
            on_batch(CaptureBatch(kind="open", scheduled_at=open_at, rows=(rows[1],)))  # type: ignore[operator]
            assert pl.read_parquet(path).height == 2
        return result

    monkeypatch.setattr("src.execution.auction_capture.capture_open_auction", fake_capture)
    code = cli.main(["auction-open", "--decisions-dir", str(tmp_path / "dec"), "--shadow-dir", str(tmp_path / "sh"), "--out", str(tmp_path / "out")])
    assert code == 0
    payload = _json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload == {"expected_rows": 1, "open_resolved": 1, "symbols": 1, "unresolved": [],
                       "failed": {}, "slots_expected": 1, "slots_captured": 1, "persist_error": None,
                       "mode": "decision", "universe_source": "today_decision", "decision_session": "2026-10-02",
                       "base_decision_session": None, "merged_at": None}
    assert (tmp_path / "out" / "2026-10" / "2026-10-02.parquet").is_file()


def test_auction_open_bad_limit_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import json as _json
    from datetime import datetime as _datetime

    import src.execution.cli as cli
    from src.research.operate import SealedDecision

    friday = date(2026, 10, 2)
    chain = (SealedDecision(
        data_session=date(2026, 10, 1), execution_session=friday,
        sealed_at=_datetime(2026, 10, 1, 20, 0, tzinfo=KRX_TZ), spec_hash="s", models_id="m",
        inputs={}, targets={}, reference={}, overlay={}, state_digest="d", prev_hash="", hash="",
    ),)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: chain)
    code = cli.main(["auction-open", "--decisions-dir", str(tmp_path / "dec"), "--shadow-dir", str(tmp_path / "sh"), "--out", str(tmp_path / "out"), "--limit", "0"])
    assert code == 1
    assert "limit" in _json.loads(capsys.readouterr().out.strip().splitlines()[-1])["error"]


def test_session_open_shifted_and_empty_symbols(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import json as _json
    from datetime import datetime as _datetime
    from types import SimpleNamespace

    import src.core.krx_calendar as _calendar
    import src.execution.cli as cli
    from src.execution.cli import _session_open
    from src.research.operate import SealedDecision

    friday = date(2026, 10, 2)
    real_calendar = _calendar.xkrx_calendar_through
    shifted = SimpleNamespace(sessions=(_datetime(2026, 10, 2, 10, 0, tzinfo=KRX_TZ),))
    monkeypatch.setattr("src.core.krx_calendar.xkrx_calendar_through", lambda day: shifted)
    assert _session_open(friday) is None
    monkeypatch.setattr("src.core.krx_calendar.xkrx_calendar_through", real_calendar)
    chain = (SealedDecision(
        data_session=date(2026, 10, 1), execution_session=friday,
        sealed_at=_datetime(2026, 10, 1, 20, 0, tzinfo=KRX_TZ), spec_hash="s", models_id="m",
        inputs={}, targets={}, reference={}, overlay={}, state_digest="d", prev_hash="", hash="",
    ),)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: chain)
    code = cli.main(["auction-open", "--decisions-dir", str(tmp_path / "dec"), "--shadow-dir", str(tmp_path / "sh"), "--out", str(tmp_path / "out")])
    assert code == 0
    assert _json.loads(capsys.readouterr().out.strip().splitlines()[-1])["symbols"] == 0


def test_today_and_closed_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import json
    from datetime import datetime

    import src.execution.cli as cli
    from src.research.operate import SealedDecision

    monkeypatch.undo()
    assert cli._today() == datetime.now(KRX_TZ).date()
    monkeypatch.setattr(cli, "_today", lambda: date(2026, 10, 4))
    decision = SealedDecision(
        date(2026, 10, 1), date(2026, 10, 2), datetime(2026, 10, 1, 20, tzinfo=KRX_TZ),
        "s", "m", {}, {}, {}, {}, "d", "", "",
    )
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: (decision,))
    assert cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path), "--out", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["symbols"] == 0
@pytest.mark.parametrize("scenario", ["closed", "late_open", "missing", "ok", "unresolved", "error"])
def test_scheduled_capture_records_outcome(tmp_path, monkeypatch, scenario):  # type: ignore[no-untyped-def]
    from datetime import date
    from types import SimpleNamespace

    from src.execution import cli
    from src.ops.run_outcome import load_run_outcomes

    day = date(2026, 10, 8)
    monkeypatch.setattr(cli, "_today", lambda: day)
    monkeypatch.setattr("src.ops.guards.trading_day", lambda _: scenario != "closed")
    monkeypatch.setattr("src.research.operate.read_chain", lambda _: (
        SimpleNamespace(execution_session=day),
    ))
    open_at = datetime(2026, 10, 8, 9, 0, tzinfo=KRX_TZ)
    monkeypatch.setattr(cli, "_session_open", lambda _: None if scenario == "late_open" else open_at)

    def capture(args):  # type: ignore[no-untyped-def]
        if scenario == "error":
            raise ValueError("secret-value")
        if scenario == "missing":
            return _full_result(mode="collect_only", universe_source="previous_decision", decision_session=None,
                                base_decision_session="2026-10-07")
        return _full_result(unresolved=["005930"] if scenario == "unresolved" else [],
                            open_resolved=0 if scenario == "unresolved" else 1)

    monkeypatch.setattr(cli, "_run_auction_open", capture)
    events = tmp_path / "events"
    rc = cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
                   "--out", str(tmp_path / "out.json"), "--events-root", str(events)])
    expected = {"closed": "SKIPPED", "late_open": "SKIPPED", "missing": "OK",
                "ok": "OK", "unresolved": "DEGRADED", "error": "DEGRADED"}[scenario]
    assert load_run_outcomes(events, day) == {"auction_open": expected}
    assert rc == (1 if expected == "DEGRADED" and scenario != "missing" else 0)
    assert "secret-value" not in (events / "2026-10" / "2026-10-08.jsonl").read_text()


def test_universe_tracker_merges_seal_mid_run_once(monkeypatch):  # type: ignore[no-untyped-def]
    from types import SimpleNamespace

    from src.execution import cli

    prior = SimpleNamespace(data_session=date(2026, 10, 6), execution_session=date(2026, 10, 7),
                            targets={"000001": 0.5})
    today = SimpleNamespace(data_session=date(2026, 10, 7), execution_session=date(2026, 10, 8),
                            targets={"000002": 0.5})
    chain = {"items": [prior]}
    monkeypatch.setattr("src.research.operate.read_chain", lambda _: tuple(chain["items"]))
    tracker = cli._UniverseTracker(Path("unused"), (), session=date(2026, 10, 8), limit=80,
                                   chain=tuple(chain["items"]), now=lambda: datetime(2026, 10, 8, 9, 0, 30, tzinfo=KRX_TZ))
    initial = tracker.initial()
    assert initial == ("000001",)
    assert tracker.metrics()["mode"] == "collect_only"
    assert tracker.metrics()["base_decision_session"] == "2026-10-07"
    assert tracker.extend(initial) == (), "no seal yet: nothing to add"
    chain["items"].append(today)
    assert tracker.extend(initial) == ("000002",)
    assert tracker.extend(tracker.universe) == (), "merge happens once per run"
    assert tracker.universe == ("000001", "000002")
    metrics = tracker.metrics()
    assert metrics["mode"] == "decision"
    assert metrics["universe_source"] == "previous_decision+today_decision"
    assert metrics["decision_session"] == "2026-10-08"
    assert metrics["merged_at"] == "2026-10-08T09:00:30+09:00"


def test_universe_tracker_merge_respects_limit(monkeypatch):  # type: ignore[no-untyped-def]
    from types import SimpleNamespace

    from src.execution import cli

    prior = SimpleNamespace(data_session=date(2026, 10, 6), execution_session=date(2026, 10, 7),
                            targets={"000001": 0.1, "000002": 0.2, "000003": 0.3})
    today = SimpleNamespace(data_session=date(2026, 10, 7), execution_session=date(2026, 10, 8),
                            targets={"000004": 0.5, "000005": 0.4})
    monkeypatch.setattr("src.research.operate.read_chain", lambda _: (prior, today))
    tracker = cli._UniverseTracker(Path("unused"), (), session=date(2026, 10, 8), limit=3,
                                   chain=(prior,), now=lambda: datetime(2026, 10, 8, 9, 0, tzinfo=KRX_TZ))
    initial = tracker.initial()
    assert len(initial) == 3
    assert tracker.extend(initial) == ()
    assert len(tracker.universe) == 3


def test_rehearse_cli_success_and_missing_keys(tmp_path, monkeypatch, capsys):  # type: ignore[no-untyped-def]
    import json as _json
    from datetime import datetime as _datetime

    import src.execution.cli as cli
    from src.execution.application.rehearsal import RehearsalReport
    from src.research.operate import SealedDecision

    session = date(2026, 10, 2)
    decision = SealedDecision(
        data_session=date(2026, 10, 1), execution_session=session,
        sealed_at=_datetime(2026, 10, 1, 20, 0, tzinfo=KRX_TZ),
        spec_hash="s", models_id="m", inputs={}, targets={"KRX:005930": 0.5},
        reference={"KRX:005930": 50000.0}, overlay={}, state_digest="d", prev_hash="", hash="h" * 32,
    )
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: (decision,))
    monkeypatch.setenv("KIS_MOCK_APP_KEY", "k")
    monkeypatch.setenv("KIS_MOCK_APP_SECRET", "s")
    monkeypatch.setenv("KIS_MOCK_ACCOUNT_NO", "12345678-01")
    monkeypatch.setenv("KIS_ENV", "vps")
    fake = RehearsalReport(
        session=session, intents=1, submitted=1, rejected=0,
        duplicates_blocked=0, reconciled=False, position_mismatches=(),
    )
    monkeypatch.setattr("src.execution.application.rehearsal.rehearse_open", lambda *a, **k: fake)
    store_path = tmp_path / "state.db"
    evidence_path = tmp_path / "evidence.json"
    code = cli.main([
        "rehearse", "--decisions-dir", str(tmp_path), "--store-path", str(store_path),
        "--evidence-path", str(evidence_path), "--nav-krw", "10000000",
        "--session", session.isoformat(),
    ])
    assert code == 0
    payload = _json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["session"] == session.isoformat()
    assert evidence_path.is_file()
    monkeypatch.delenv("KIS_MOCK_APP_KEY", raising=False)
    code = cli.main([
        "rehearse", "--decisions-dir", str(tmp_path), "--store-path", str(store_path),
        "--evidence-path", str(evidence_path), "--nav-krw", "10000000",
        "--session", session.isoformat(),
    ])
    assert code == 1
    monkeypatch.setenv("KIS_MOCK_APP_KEY", "k")
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: ())
    code = cli.main([
        "rehearse", "--decisions-dir", str(tmp_path), "--store-path", str(store_path),
        "--evidence-path", str(evidence_path), "--nav-krw", "10000000",
        "--session", session.isoformat(),
    ])
    assert code == 1
    capsys.readouterr()
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: (decision,))
    code = cli.main([
        "rehearse", "--decisions-dir", str(tmp_path), "--store-path", str(store_path),
        "--evidence-path", str(evidence_path), "--nav-krw", "10000000",
        "--session", "2026-10-05",
    ])
    assert code == 1
    capsys.readouterr()
    monkeypatch.setattr(cli, "_today", lambda: session)
    code = cli.main([
        "rehearse", "--decisions-dir", str(tmp_path), "--store-path", str(store_path),
        "--evidence-path", str(evidence_path), "--nav-krw", "10000000",
    ])
    assert code == 0
    capsys.readouterr()
    second_session = date(2026, 10, 5)
    decision2 = SealedDecision(
        data_session=date(2026, 10, 2), execution_session=second_session,
        sealed_at=_datetime(2026, 10, 2, 20, 0, tzinfo=KRX_TZ),
        spec_hash="s", models_id="m", inputs={}, targets={"KRX:005930": 0.5},
        reference={"KRX:005930": 50000.0}, overlay={}, state_digest="d", prev_hash="", hash="h" * 32,
    )
    fake2 = RehearsalReport(
        session=second_session, intents=1, submitted=1, rejected=0,
        duplicates_blocked=0, reconciled=False, position_mismatches=(),
    )
    monkeypatch.setattr(
        "src.research.operate.read_chain", lambda path: (decision, decision2)
    )
    monkeypatch.setattr("src.execution.application.rehearsal.rehearse_open", lambda *a, **k: fake2)
    code = cli.main([
        "rehearse", "--decisions-dir", str(tmp_path), "--store-path", str(store_path),
        "--evidence-path", str(evidence_path), "--nav-krw", "10000000",
        "--session", second_session.isoformat(),
    ])
    assert code == 0
    capsys.readouterr()
    evidence_path.write_text("corrupt{", encoding="utf-8")
    code = cli.main([
        "rehearse", "--decisions-dir", str(tmp_path), "--store-path", str(store_path),
        "--evidence-path", str(evidence_path), "--nav-krw", "10000000",
        "--session", second_session.isoformat(),
    ])
    assert code == 0


def _full_result(**overrides):  # type: ignore[no-untyped-def]
    base: dict[str, object] = {"symbols": 1, "expected_rows": 1, "open_resolved": 1, "unresolved": [],
                               "failed": {}, "slots_expected": 1, "slots_captured": 1, "persist_error": None,
                               "mode": "decision", "universe_source": "today_decision",
                               "decision_session": "2026-10-08", "base_decision_session": None, "merged_at": None}
    base.update(overrides)
    return base


def test_early_returns_carry_full_shape(tmp_path, monkeypatch, capsys):  # type: ignore[no-untyped-def]
    import json as _json

    import src.execution.cli as cli

    monkeypatch.setattr("src.research.operate.read_chain", lambda path: ())
    code = cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path), "--out", str(tmp_path)])
    assert code == 0
    payload = _json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload == {"symbols": 0, "expected_rows": 0, "open_resolved": 0, "unresolved": [],
                       "failed": {}, "slots_expected": 0, "slots_captured": 0, "persist_error": None,
                       "mode": "collect_only", "universe_source": "none", "decision_session": None,
                       "base_decision_session": None, "merged_at": None}


def test_killed_after_first_slot_keeps_rows(tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    from datetime import datetime as _datetime

    import src.execution.cli as cli
    from src.execution.auction_capture import AuctionRow, CaptureBatch
    from src.ops.run_outcome import load_run_outcomes
    from src.research.operate import SealedDecision

    friday = date(2026, 10, 2)
    chain = (SealedDecision(data_session=date(2026, 10, 1), execution_session=friday,
             sealed_at=_datetime(2026, 10, 1, 20, 0, tzinfo=KRX_TZ), spec_hash="s", models_id="m",
             inputs={}, targets={"KRX:005930": 0.5}, reference={}, overlay={}, state_digest="d", prev_hash="", hash=""),)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: chain)
    monkeypatch.setattr("src.integrations.kis.build_pool_client", lambda policy, admission_class=None: object())
    open_at = _datetime(2026, 10, 2, 9, 0, tzinfo=KRX_TZ)
    row = AuctionRow(friday, "005930", "expected", open_at, open_at, "{}", "[]")

    def fake_capture(client, symbols, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["on_batch"](CaptureBatch(kind="expected", scheduled_at=open_at, rows=(row,)))
        raise RuntimeError("boom")

    monkeypatch.setattr("src.execution.auction_capture.capture_open_auction", fake_capture)
    events = tmp_path / "events"
    rc = cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
                   "--out", str(tmp_path / "out"), "--events-root", str(events)])
    assert rc == 1
    assert (tmp_path / "out" / "2026-10" / "2026-10-02.parquet").is_file()
    assert load_run_outcomes(events, friday) == {"auction_open": "DEGRADED"}


def test_fallback_when_capture_ignores_on_batch(tmp_path, monkeypatch, capsys):  # type: ignore[no-untyped-def]
    import json as _json
    from datetime import datetime as _datetime

    import src.execution.cli as cli
    from src.execution.auction_capture import AuctionRow, CaptureResult
    from src.research.operate import SealedDecision

    friday = date(2026, 10, 2)
    chain = (SealedDecision(data_session=date(2026, 10, 1), execution_session=friday,
             sealed_at=_datetime(2026, 10, 1, 20, 0, tzinfo=KRX_TZ), spec_hash="s", models_id="m",
             inputs={}, targets={"KRX:005930": 0.5}, reference={}, overlay={}, state_digest="d", prev_hash="", hash=""),)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: chain)
    monkeypatch.setattr("src.integrations.kis.build_pool_client", lambda policy, admission_class=None: object())
    open_at = _datetime(2026, 10, 2, 9, 0, tzinfo=KRX_TZ)
    rows = (AuctionRow(friday, "005930", "expected", open_at, open_at, "{}", "[]"),)
    monkeypatch.setattr("src.execution.auction_capture.capture_open_auction",
                        lambda client, symbols, **kwargs: CaptureResult(rows=rows, failed={}, slots_expected=1, slots_captured=1))
    assert cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path), "--out", str(tmp_path / "out")]) == 0
    payload = _json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["failed"] == {}
    assert payload["persist_error"] is None
    assert (tmp_path / "out" / "2026-10" / "2026-10-02.parquet").is_file()


def test_persist_failure_isolated_and_reconciled(tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    from datetime import datetime as _datetime

    import src.execution.auction_capture as ac
    import src.execution.cli as cli
    from src.execution.auction_capture import AuctionRow, CaptureBatch, CaptureResult
    from src.research.operate import SealedDecision

    friday = date(2026, 10, 2)
    chain = (SealedDecision(data_session=date(2026, 10, 1), execution_session=friday,
             sealed_at=_datetime(2026, 10, 1, 20, 0, tzinfo=KRX_TZ), spec_hash="s", models_id="m",
             inputs={}, targets={"KRX:005930": 0.5}, reference={}, overlay={}, state_digest="d", prev_hash="", hash=""),)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: chain)
    monkeypatch.setattr("src.integrations.kis.build_pool_client", lambda policy, admission_class=None: object())
    open_at = _datetime(2026, 10, 2, 9, 0, tzinfo=KRX_TZ)
    rows = (AuctionRow(friday, "005930", "expected", open_at, open_at, "{}", "[]"),
            AuctionRow(friday, "005930", "open", open_at, open_at, "{}", "{}"))

    def fake_capture(client, symbols, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["on_batch"](CaptureBatch(kind="expected", scheduled_at=open_at, rows=(rows[0],)))
        kwargs["on_batch"](CaptureBatch(kind="open", scheduled_at=open_at, rows=(rows[1],)))
        return CaptureResult(rows=rows, failed={}, slots_expected=1, slots_captured=1)

    monkeypatch.setattr("src.execution.auction_capture.capture_open_auction", fake_capture)
    real_write = ac.write_auction_rows
    calls = {"n": 0}

    def flaky(root, r):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("disk")
        return real_write(root, r)

    monkeypatch.setattr("src.execution.auction_capture.write_auction_rows", flaky)
    events = tmp_path / "events"
    rc = cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
                   "--out", str(tmp_path / "out"), "--events-root", str(events)])
    assert rc == 1
    import polars as pl
    assert pl.read_parquet(tmp_path / "out" / "2026-10" / "2026-10-02.parquet").height == 2

    monkeypatch.setattr("src.execution.auction_capture.write_auction_rows", lambda root, r: (_ for _ in ()).throw(OSError("disk")))
    rc = cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
                   "--out", str(tmp_path / "out2"), "--events-root", str(events)])
    assert rc == 1


@pytest.mark.parametrize(("metrics", "reason"), [
    (_full_result(slots_captured=2, slots_expected=3), "slots_incomplete"),
    (_full_result(failed={"005930": "RuntimeError"}), "symbol_failed"),
    (_full_result(persist_error="OSError"), "persist_failed"),
    (_full_result(unresolved=["005930"]), "unresolved_auction"),
    (_full_result(symbols=10, unresolved=["005930", "000660", "035420"], open_resolved=7), "unresolved_auction"),
    (_full_result(slots_captured=0, slots_expected=2, failed={"005930": "RuntimeError"}, unresolved=["005930", "000660"],
                  symbols=2), "slots_incomplete,symbol_failed,unresolved_auction"),
])
def test_scheduled_degraded_reasons(tmp_path, monkeypatch, metrics, reason):  # type: ignore[no-untyped-def]
    import json as _json
    from datetime import datetime

    from src.execution import cli

    day = date(2026, 10, 8)
    open_at = datetime(2026, 10, 8, 9, 0, tzinfo=KRX_TZ)
    monkeypatch.setattr(cli, "_today", lambda: day)
    monkeypatch.setattr("src.ops.guards.trading_day", lambda _: True)
    monkeypatch.setattr(cli, "_session_open", lambda _: open_at)
    monkeypatch.setattr(cli, "_run_auction_open", lambda args: dict(metrics))
    events = tmp_path / "events"
    rc = cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
                   "--out", str(tmp_path / "o"), "--events-root", str(events)])
    assert rc == 1
    line = (events / "2026-10" / "2026-10-08.jsonl").read_text().strip().splitlines()[-1]
    assert _json.loads(line)["reason"] == reason


def test_clean_run_stays_ok(tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    from datetime import datetime

    from src.execution import cli
    from src.ops.run_outcome import load_run_outcomes

    day = date(2026, 10, 8)
    open_at = datetime(2026, 10, 8, 9, 0, tzinfo=KRX_TZ)
    monkeypatch.setattr(cli, "_today", lambda: day)
    monkeypatch.setattr("src.ops.guards.trading_day", lambda _: True)
    monkeypatch.setattr(cli, "_session_open", lambda _: open_at)
    emitted: list[dict] = []
    monkeypatch.setattr(cli, "_run_auction_open", lambda args: _full_result())
    monkeypatch.setattr(cli, "_emit", emitted.append)
    events = tmp_path / "events"
    assert cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
                     "--out", str(tmp_path / "o"), "--events-root", str(events)]) == 0
    assert load_run_outcomes(events, day) == {"auction_open": "OK"}
    assert emitted
    assert emitted[0]["slots_captured"] == 1


def test_slot_margin_flag(tmp_path, monkeypatch, capsys):  # type: ignore[no-untyped-def]
    import json as _json
    from datetime import datetime as _datetime

    import src.execution.cli as cli
    from src.execution.auction_capture import CaptureResult
    from src.research.operate import SealedDecision

    friday = date(2026, 10, 2)
    chain = (SealedDecision(data_session=date(2026, 10, 1), execution_session=friday,
             sealed_at=_datetime(2026, 10, 1, 20, 0, tzinfo=KRX_TZ), spec_hash="s", models_id="m",
             inputs={}, targets={"KRX:005930": 0.5}, reference={}, overlay={}, state_digest="d", prev_hash="", hash=""),)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: chain)
    monkeypatch.setattr("src.integrations.kis.build_pool_client", lambda policy, admission_class=None: policy)
    seen: dict[str, object] = {}

    def fake_capture(client, symbols, **kwargs):  # type: ignore[no-untyped-def]
        seen.update({"margin": kwargs["policy"].slot_margin_s, "estimate": kwargs["policy"].call_estimate_s})
        assert kwargs["policy"].call_estimate_s == client.min_interval_seconds
        return CaptureResult(rows=(), failed={}, slots_expected=0, slots_captured=0)

    monkeypatch.setattr("src.execution.auction_capture.capture_open_auction", fake_capture)
    assert cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
                     "--out", str(tmp_path / "o"), "--slot-margin-s", "2.5"]) == 0
    assert seen["margin"] == 2.5
    capsys.readouterr()
    assert cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
                     "--out", str(tmp_path / "o"), "--slot-margin-s", "-1"]) == 1
    assert "slot_margin_s" in _json.loads(capsys.readouterr().out)["error"]


def test_persister_keeps_first_failure_and_empty_finalize(tmp_path):  # type: ignore[no-untyped-def]
    from src.execution.cli import _make_persister
    from src.execution.auction_capture import AuctionRow, CaptureBatch
    from datetime import datetime

    day = date(2026, 10, 2)
    open_at = datetime(2026, 10, 2, 9, 0, tzinfo=KRX_TZ)
    row = AuctionRow(day, "005930", "expected", open_at, open_at, "{}", "[]")
    import unittest.mock as mock

    import src.execution.auction_capture as ac

    with mock.patch.object(ac, "write_auction_rows", side_effect=OSError("disk")):
        persist = _make_persister(tmp_path / "out")
        persist.on_batch(CaptureBatch(kind="expected", scheduled_at=open_at, rows=(row,)))
        assert persist.persist_error == "OSError"
    with mock.patch.object(ac, "write_auction_rows", side_effect=ValueError("other")):
        persist.finalize([row])
        assert persist.persist_error == "OSError"
    with mock.patch.object(ac, "write_auction_rows", side_effect=ValueError("other")):
        persist3 = _make_persister(tmp_path / "out3")
        persist3.finalize([row])
        assert persist3.persist_error == "ValueError"
    persist2 = _make_persister(tmp_path / "out2")
    persist2.finalize([])
    assert persist2.persist_error is None


def test_scheduled_capture_rejects_invalid_slots(tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    from datetime import datetime

    from src.execution import cli
    from src.ops.run_outcome import load_run_outcomes

    day = date(2026, 10, 8)
    open_at = datetime(2026, 10, 8, 9, 0, tzinfo=KRX_TZ)
    monkeypatch.setattr(cli, "_today", lambda: day)
    monkeypatch.setattr("src.ops.guards.trading_day", lambda _: True)
    monkeypatch.setattr(cli, "_session_open", lambda _: open_at)
    monkeypatch.setattr(cli, "_run_auction_open", lambda args: _full_result(slots_expected=None, slots_captured=None))
    events = tmp_path / "events"
    assert cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
                     "--out", str(tmp_path / "o"), "--events-root", str(events)]) == 1
    assert load_run_outcomes(events, day) == {"auction_open": "DEGRADED"}


@pytest.mark.parametrize("margin", ["-1", "nan", "inf"])
def test_invalid_margin_rejected_before_empty_chain(tmp_path, monkeypatch, capsys, margin):  # type: ignore[no-untyped-def]
    import json

    from src.execution import cli

    monkeypatch.setattr("src.research.operate.read_chain", lambda _: ())
    assert cli.main([
        "auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
        "--out", str(tmp_path / "out"), "--slot-margin-s", margin,
    ]) == 1
    assert "slot_margin_s" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize("metrics", [
    _full_result(symbols=10, unresolved=["104620"], open_resolved=9),
    _full_result(symbols=10, unresolved=["104620", "038950"], open_resolved=8),
])
def test_few_untraded_names_do_not_degrade_the_run(tmp_path, monkeypatch, metrics):  # type: ignore[no-untyped-def]
    from datetime import datetime

    from src.execution import cli
    from src.ops.run_outcome import load_run_outcomes

    day = date(2026, 10, 8)
    open_at = datetime(2026, 10, 8, 9, 0, tzinfo=KRX_TZ)
    monkeypatch.setattr(cli, "_today", lambda: day)
    monkeypatch.setattr("src.ops.guards.trading_day", lambda _: True)
    monkeypatch.setattr(cli, "_session_open", lambda _: open_at)
    monkeypatch.setattr(cli, "_run_auction_open", lambda args: dict(metrics))
    events = tmp_path / "events"
    rc = cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
                   "--out", str(tmp_path / "o"), "--events-root", str(events)])
    assert rc == 0
    assert load_run_outcomes(events, day) == {"auction_open": "OK"}


def test_auction_open_unexpected_exception_logs_traceback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    import logging
    from types import SimpleNamespace

    from src.execution import cli
    from src.ops.run_outcome import load_run_outcomes

    day = date(2026, 10, 8)
    monkeypatch.setattr(cli, "_today", lambda: day)
    monkeypatch.setattr("src.ops.guards.trading_day", lambda _: True)
    monkeypatch.setattr("src.research.operate.read_chain", lambda _: (SimpleNamespace(execution_session=day),))
    open_at = datetime(2026, 10, 8, 9, 0, tzinfo=KRX_TZ)
    monkeypatch.setattr(cli, "_session_open", lambda _: open_at)

    def boom(args):  # type: ignore[no-untyped-def]
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, "_run_auction_open", boom)
    events = tmp_path / "events"
    caplog.set_level(logging.ERROR, logger="src.execution.cli")
    rc = cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
                   "--out", str(tmp_path / "out.json"), "--events-root", str(events)])
    assert rc == 1
    assert load_run_outcomes(events, day) == {"auction_open": "DEGRADED"}
    failed = [r for r in caplog.records if "stage=auction_open status=failed" in r.getMessage()]
    assert len(failed) == 1
    assert failed[0].levelno == logging.ERROR
    assert failed[0].exc_info is not None
    assert "error=RuntimeError" in failed[0].getMessage()


def _scheduled_run(tmp_path, monkeypatch, metrics):  # type: ignore[no-untyped-def]
    from src.execution import cli
    from src.ops.run_outcome import load_run_outcomes

    day = date(2026, 10, 8)
    monkeypatch.setattr(cli, "_today", lambda: day)
    monkeypatch.setattr("src.ops.guards.trading_day", lambda _: True)
    monkeypatch.setattr(cli, "_session_open", lambda _: datetime(2026, 10, 8, 9, 0, tzinfo=KRX_TZ))
    monkeypatch.setattr(cli, "_run_auction_open", lambda args: dict(metrics))
    events = tmp_path / "events"
    rc = cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
                   "--out", str(tmp_path / "o"), "--events-root", str(events)])
    return rc, events, load_run_outcomes(events, day)


def test_collect_only_degraded_exits_zero(tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    import json as _json

    metrics = _full_result(mode="collect_only", universe_source="previous_decision", decision_session=None,
                           base_decision_session="2026-10-07", slots_captured=1, slots_expected=2)
    rc, events, outcomes = _scheduled_run(tmp_path, monkeypatch, metrics)
    assert rc == 0
    assert outcomes == {"auction_open": "DEGRADED"}
    line = (events / "2026-10" / "2026-10-08.jsonl").read_text().strip().splitlines()[-1]
    assert _json.loads(line)["reason"] == "collect_only:no_decision,slots_incomplete"


def test_decision_at_start_failure_keeps_exit_one(tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    import json as _json

    rc, events, outcomes = _scheduled_run(tmp_path, monkeypatch, _full_result(failed={"005930": "RuntimeError"}))
    assert rc == 1
    assert outcomes == {"auction_open": "DEGRADED"}
    line = (events / "2026-10" / "2026-10-08.jsonl").read_text().strip().splitlines()[-1]
    assert _json.loads(line)["reason"] == "symbol_failed"


def test_empty_universe_is_skipped(tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    rc, _events, outcomes = _scheduled_run(tmp_path, monkeypatch, _full_result(symbols=0))
    assert rc == 0
    assert outcomes == {"auction_open": "SKIPPED"}


def test_scheduled_capture_terminated_records_event(tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    import signal

    import src.execution.cli as cli
    from src.ops.job_runtime import JobTerminated
    from src.ops.run_outcome import load_latest_run_event

    day = date(2026, 10, 2)
    monkeypatch.setattr(cli, "_today", lambda: day)
    monkeypatch.setattr(cli, "_scheduled_capture", lambda args: (_ for _ in ()).throw(JobTerminated(signal.SIGTERM)))
    monkeypatch.setattr("src.ops.job_runtime.install_termination_handler", lambda: None)
    events = tmp_path / "events"
    rc = cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
                   "--out", str(tmp_path / "out"), "--events-root", str(events)])
    assert rc == 143
    event = load_latest_run_event(events, day, "auction_open")
    assert event is not None
    assert (event["outcome"], event["reason"]) == ("DEGRADED", "terminated:SIGTERM")


def test_execution_main_configures_logging(monkeypatch, tmp_path):  # type: ignore[no-untyped-def]
    import src.execution.cli as cli

    calls: list[str] = []
    monkeypatch.setattr("src.ops.job_runtime.configure_job_logging", lambda: calls.append("configured"))
    monkeypatch.setattr("src.ops.job_runtime.install_termination_handler", lambda: None)
    monkeypatch.setattr(cli, "_scheduled_capture", lambda args: 0)
    cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
              "--out", str(tmp_path / "out"), "--events-root", str(tmp_path / "events")])
    assert calls == ["configured"]
    monkeypatch.setattr(cli, "_run_auction_open", lambda args: {"symbols": 0})
    cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
              "--out", str(tmp_path / "out")])
    assert calls == ["configured", "configured"]


def test_scheduled_terminated_record_failure_is_logged(tmp_path, monkeypatch, caplog):  # type: ignore[no-untyped-def]
    import signal

    import src.execution.cli as cli
    from src.ops.job_runtime import JobTerminated

    def _broken(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise OSError("events disk gone")

    monkeypatch.setattr(cli, "_scheduled_capture", lambda args: (_ for _ in ()).throw(JobTerminated(signal.SIGTERM)))
    monkeypatch.setattr("src.ops.run_outcome.record_run_outcome", _broken)
    monkeypatch.setattr("src.ops.job_runtime.install_termination_handler", lambda: None)
    with caplog.at_level("ERROR"):
        rc = cli.main(["auction-open", "--decisions-dir", str(tmp_path), "--shadow-dir", str(tmp_path),
                       "--out", str(tmp_path / "out"), "--events-root", str(tmp_path / "events")])
    assert rc == 143
    assert any("record_failed" in record.getMessage() for record in caplog.records)
