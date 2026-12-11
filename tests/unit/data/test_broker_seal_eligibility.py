"""Broker series compare and fail-closed seal eligibility invariants (shadow only)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

SESSION = date(2026, 1, 5)
POLICY_PATH = Path("config/data/broker_seal.toml")
NOW = datetime(2026, 1, 6, 8, 0, tzinfo=UTC)


def _policy(**overrides):  # type: ignore[no-untyped-def]
    from src.data.broker_seal_eligibility import load_broker_seal_policy

    policy = load_broker_seal_policy(POLICY_PATH)
    return policy.model_copy(update=overrides) if overrides else policy


def _broker_compare(**overrides):  # type: ignore[no-untyped-def]
    report = {
        "base_eq_rate": 1.0, "close_eq_rate": 1.0, "open_eq_rate": 1.0, "high_eq_rate": 1.0,
        "low_eq_rate": 1.0, "volume_eq_rate": 1.0, "value_rel_p99": 0.0, "missed": False,
    }
    report.update(overrides)
    return report


def _series(**overrides):  # type: ignore[no-untyped-def]
    policy = _policy()
    report = {
        "session": SESSION.isoformat(),
        "index_abs_diff": dict.fromkeys(policy.index_codes, 0.0),
        "index_ratio": dict.fromkeys(policy.index_codes, 1.0),
        "etf_close_eq": dict.fromkeys(policy.series_etfs, True),
        "missing": [],
    }
    report.update(overrides)
    return report


def _write_pair(state_root: Path, *, compare, series, iso: str = SESSION.isoformat()) -> None:  # type: ignore[no-untyped-def]
    from src.data.broker_daily_panel import BROKER_COMPARE_DIR
    from src.data.broker_seal_eligibility import BROKER_SERIES_COMPARE_DIR

    for folder, report in ((BROKER_COMPARE_DIR, compare), (BROKER_SERIES_COMPARE_DIR, series)):
        if report is None:
            continue
        target = state_root / folder / f"{iso}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report), encoding="utf-8")


def _evaluate(state_root: Path, policy=None):  # type: ignore[no-untyped-def]
    from src.data.broker_seal_eligibility import evaluate_seal_eligibility

    return evaluate_seal_eligibility(state_root=state_root, policy=policy or _policy(), now=NOW)


def test_policy_loads_repository_config_with_exact_fields() -> None:
    policy = _policy()

    assert policy.index_codes == {"코스피 200": "3001", "코스닥 150": "2203"}
    assert policy.series_etfs == ("251340", "114800", "153130")
    assert str(policy.index_scale) == "1"
    assert policy.min_evidence_sessions == 1


def test_policy_rejects_unknown_key(tmp_path: Path) -> None:
    from src.data.broker_seal_eligibility import load_broker_seal_policy

    target = tmp_path / "seal.toml"
    target.write_text(POLICY_PATH.read_text(encoding="utf-8") + "surprise = 1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid"):
        load_broker_seal_policy(target)


def test_compare_series_session_reports_ratio_diff_and_missing() -> None:
    from src.data.broker_seal_eligibility import compare_series_session

    payload = {"rows": [
        {"code": "3001", "market_div": "U", "Prpr": 100.0},
        {"code": "2203", "market_div": "U", "Prpr": 200.0},
        {"code": "251340", "market_div": "J", "Prpr": 50},
        {"code": "114800", "market_div": "J", "Prpr": 60},
    ]}
    hedge = {"index_name": "코스닥 150", "index_level": 200.0, "ticker": "251340", "inverse_close": 50}
    trend = {"index_name": "코스피 200", "index_level": 100.5, "ticker": "114800", "inverse_close": 61}
    cash = {"ticker": "153130", "cash_close": 10000}

    report = compare_series_session(
        payload=payload, hedge=hedge, trend=trend, cash=cash, policy=_policy(), session=SESSION,
    )

    assert report["index_abs_diff"]["코스닥 150"] == 0.0
    assert report["index_abs_diff"]["코스피 200"] == pytest.approx(0.5)
    assert report["index_ratio"]["코스피 200"] == pytest.approx(100.0 / 100.5)
    assert report["etf_close_eq"] == {"251340": True, "114800": False, "153130": None}
    assert report["missing"] == ["153130"]
    assert report["session"] == SESSION.isoformat()


def test_all_pass_is_eligible_and_records_evidence_session(tmp_path: Path) -> None:
    _write_pair(tmp_path, compare=_broker_compare(), series=_series())

    verdict = _evaluate(tmp_path)

    assert verdict.eligible is True
    assert verdict.reasons == ()
    assert verdict.evidence_sessions == (SESSION.isoformat(),)


@pytest.mark.parametrize(
    ("compare_overrides", "expected"),
    [
        ({"base_eq_rate": 0.5}, "base_eq"),
        ({"close_eq_rate": 0.9}, "close_eq"),
        ({"high_eq_rate": 0.0}, "ohlc_eq:high"),
        ({"volume_eq_rate": 0.5}, "volume_eq"),
        ({"value_rel_p99": 0.5}, "value_rel_p99"),
        ({"base_eq_rate": None}, "base_eq"),
    ],
)
def test_broker_rule_reasons_fire(tmp_path: Path, compare_overrides, expected) -> None:  # type: ignore[no-untyped-def]
    _write_pair(tmp_path, compare=_broker_compare(**compare_overrides), series=_series())

    verdict = _evaluate(tmp_path)

    assert verdict.eligible is False
    assert expected in verdict.reasons


def test_series_rule_reasons_fire(tmp_path: Path) -> None:
    policy = _policy()
    series = _series(
        index_abs_diff={"코스피 200": 0.01, "코스닥 150": 0.0},
        index_ratio={"코스피 200": 1.0, "코스닥 150": 1.0},
        etf_close_eq={"251340": False, "114800": True, "153130": None},
    )
    _write_pair(tmp_path, compare=_broker_compare(), series=series)

    verdict = _evaluate(tmp_path, policy)

    assert "index_diff:코스피 200" in verdict.reasons
    assert "etf_close:251340" in verdict.reasons
    assert "series_missing:153130" in verdict.reasons


def test_index_scale_times_hundred_is_mismatch(tmp_path: Path) -> None:
    series = _series(index_ratio={"코스피 200": 100.0, "코스닥 150": 1.0})
    _write_pair(tmp_path, compare=_broker_compare(), series=series)

    verdict = _evaluate(tmp_path)

    assert verdict.eligible is False
    assert "index_scale_mismatch:코스피 200" in verdict.reasons


def test_no_evidence_is_fail_closed(tmp_path: Path) -> None:
    verdict = _evaluate(tmp_path)

    assert verdict.eligible is False
    assert verdict.reasons == ("no_evidence",)
    assert verdict.evidence_sessions == ()


def test_missed_session_and_series_only_session_are_not_evidence(tmp_path: Path) -> None:
    _write_pair(tmp_path, compare={"session": "2026-01-05", "missed": True}, series=_series())
    _write_pair(tmp_path, compare=None, series=_series(), iso="2026-01-02")

    verdict = _evaluate(tmp_path)

    assert verdict.eligible is False
    assert verdict.reasons == ("no_evidence",)


def test_eligibility_file_is_written_atomically_and_overwritten(tmp_path: Path) -> None:
    _write_pair(tmp_path, compare=_broker_compare(), series=_series())
    _evaluate(tmp_path)
    _write_pair(tmp_path, compare=_broker_compare(base_eq_rate=0.0), series=_series())
    _evaluate(tmp_path)

    target = tmp_path / "broker_shadow" / "eligibility.json"
    document = json.loads(target.read_text(encoding="utf-8"))
    assert document["eligible"] is False
    assert "base_eq" in document["reasons"]
    assert document["evaluated_at"] == NOW.isoformat()
    assert [path.name for path in target.parent.iterdir() if path.name.endswith(".tmp")] == []


def test_series_compare_is_written_once(tmp_path: Path) -> None:
    from src.data.broker_seal_eligibility import write_series_compare

    first = write_series_compare({"session": SESSION.isoformat(), "v": 1}, state_root=tmp_path, session=SESSION)
    second = write_series_compare({"session": SESSION.isoformat(), "v": 2}, state_root=tmp_path, session=SESSION)

    assert first is not None
    assert second is None
    assert json.loads(first.read_text(encoding="utf-8"))["v"] == 1


def test_policy_load_reports_unreadable_and_invalid_toml(tmp_path: Path) -> None:
    from src.data.broker_seal_eligibility import load_broker_seal_policy

    with pytest.raises(ValueError, match="unreadable"):
        load_broker_seal_policy(tmp_path / "absent.toml")
    broken = tmp_path / "broken.toml"
    broken.write_text("index_codes = [\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid TOML"):
        load_broker_seal_policy(broken)


def test_compare_marks_index_missing_when_broker_rows_absent() -> None:
    from src.data.broker_seal_eligibility import compare_series_session

    report = compare_series_session(
        payload={"rows": None},
        hedge={"index_name": "코스닥 150", "index_level": 200.0},
        trend={"index_name": "코스피 200", "index_level": 100.0},
        cash=None,
        policy=_policy(),
        session=SESSION,
    )

    assert report["index_abs_diff"] == {"코스피 200": None, "코스닥 150": None}
    assert report["index_ratio"] == {"코스피 200": None, "코스닥 150": None}
    assert set(report["missing"]) >= {"코스피 200", "코스닥 150", "153130"}


def test_compare_tolerates_absent_hedge_row() -> None:
    from src.data.broker_seal_eligibility import compare_series_session

    report = compare_series_session(
        payload={"rows": [{"code": "3001", "Prpr": 100.0}]},
        hedge=None,
        trend={"index_name": "코스피 200", "index_level": 100.0},
        cash=None,
        policy=_policy(),
        session=SESSION,
    )

    assert report["index_abs_diff"]["코스피 200"] == 0.0
    assert report["index_abs_diff"]["코스닥 150"] is None


def test_corrupt_compare_json_is_not_evidence(tmp_path: Path) -> None:
    from src.data.broker_daily_panel import BROKER_COMPARE_DIR
    from src.data.broker_seal_eligibility import BROKER_SERIES_COMPARE_DIR

    _write_pair(tmp_path, compare=None, series=_series())
    corrupt = tmp_path / BROKER_COMPARE_DIR / f"{SESSION.isoformat()}.json"
    corrupt.parent.mkdir(parents=True, exist_ok=True)
    corrupt.write_text("{not json", encoding="utf-8")
    assert (tmp_path / BROKER_SERIES_COMPARE_DIR / f"{SESSION.isoformat()}.json").is_file()

    verdict = _evaluate(tmp_path)

    assert verdict.eligible is False
    assert verdict.reasons == ("no_evidence",)


def test_missing_index_values_report_series_missing(tmp_path: Path) -> None:
    series = _series(index_abs_diff={}, index_ratio={})
    _write_pair(tmp_path, compare=_broker_compare(), series=series)

    verdict = _evaluate(tmp_path)

    assert "series_missing:코스피 200" in verdict.reasons
    assert "series_missing:코스닥 150" in verdict.reasons


def test_evidence_scan_stops_at_min_evidence_sessions(tmp_path: Path) -> None:
    _write_pair(tmp_path, compare=_broker_compare(), series=_series(), iso="2026-01-05")
    _write_pair(tmp_path, compare=_broker_compare(), series=_series(), iso="2026-01-02")

    verdict = _evaluate(tmp_path)

    assert verdict.eligible is True
    assert verdict.evidence_sessions == ("2026-01-05",)


def test_compare_parses_broker_decimal_strings() -> None:
    from src.data.broker_seal_eligibility import compare_series_session, load_broker_seal_policy

    policy = load_broker_seal_policy(POLICY_PATH)
    codes = list(policy.index_codes.items())
    rows = [{"code": code, "Prpr": "1199.73"} for _, code in codes]
    rows += [{"code": ticker, "Prpr": "2625"} for ticker in policy.series_etfs[:-1]]
    rows.append({"code": policy.series_etfs[-1], "Prpr": "n/a"})
    hedge = {"index_name": codes[0][0], "index_level": 1199.73, "ticker": policy.series_etfs[0], "inverse_close": 2625}
    report = compare_series_session(
        payload={"rows": rows}, hedge=hedge, trend=None, cash=None, policy=policy, session=SESSION
    )
    assert report["index_abs_diff"][codes[0][0]] == 0.0
    assert report["etf_close_eq"][policy.series_etfs[0]] is True
    assert policy.series_etfs[-1] in report["missing"]


def test_incomplete_series_compare_is_replaced_but_complete_is_kept(tmp_path: Path) -> None:
    from src.data.broker_seal_eligibility import write_series_compare

    iso = SESSION.isoformat()
    assert write_series_compare({"session": iso, "missing": ["x"]}, state_root=tmp_path, session=SESSION) is not None
    assert write_series_compare({"session": iso, "missing": [], "v": 1}, state_root=tmp_path, session=SESSION) is not None
    assert write_series_compare({"session": iso, "missing": [], "v": 2}, state_root=tmp_path, session=SESSION) is None
