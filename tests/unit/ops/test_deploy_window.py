"""Deploy blackout window invariants."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

import src.ops.deploy_window as window
from src.ops.deploy_window import BLACKOUT_EXIT, _wait_until_clear, in_blackout, main

KRX_TZ = ZoneInfo("Asia/Seoul")


def _at(day: int, hour: int, minute: int) -> datetime:
    return datetime(2026, 10, day, hour, minute, tzinfo=KRX_TZ)


def test_blackout_windows_are_half_open() -> None:
    assert in_blackout(_at(8, 8, 20)) is True
    assert in_blackout(_at(8, 9, 10)) is True
    assert in_blackout(_at(8, 8, 50)) is True
    assert in_blackout(_at(8, 9, 40)) is False
    assert in_blackout(_at(8, 15, 10)) is True
    assert in_blackout(_at(8, 15, 43)) is False
    assert in_blackout(_at(8, 18, 20)) is True
    assert in_blackout(_at(8, 21, 50)) is False
    assert in_blackout(_at(8, 12, 0)) is False


def test_blackout_skips_weekends_and_naive_input() -> None:
    assert in_blackout(datetime(2026, 10, 10, 9, 0, tzinfo=KRX_TZ)) is False
    assert in_blackout(datetime(2026, 10, 11, 19, 0, tzinfo=KRX_TZ)) is False
    assert in_blackout(datetime(2026, 10, 8, 8, 30)) is True


def test_wait_blocks_until_clear() -> None:
    plan = [_at(8, 8, 30), _at(8, 8, 31), _at(8, 12, 0)]
    calls: list[float] = []
    _wait_until_clear(lambda: plan.pop(0), calls.append)
    assert len(calls) == 2


def test_main_exit_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    assert main([]) in (0, BLACKOUT_EXIT)
    calls: list[float] = []
    seq = [_at(8, 8, 30), _at(8, 12, 0)]

    class _Clock:
        @staticmethod
        def now(tz: object = None) -> datetime:
            return seq.pop(0)

    monkeypatch.setattr(window, "datetime", _Clock)
    monkeypatch.setattr(window.time, "sleep", calls.append)
    assert main(["--wait"]) == 0
    assert len(calls) == 1


def test_windows_payload_mirrors_blackouts(capsys: pytest.CaptureFixture[str]) -> None:
    import json

    payload = window.windows_payload()
    assert payload["project"] == "k-stock-engine"
    windows = payload["windows"]
    assert isinstance(windows, list)
    assert len({item["name"] for item in windows}) == len(window.BLACKOUTS) == len(windows)
    for item, (start, end) in zip(windows, window.BLACKOUTS, strict=True):
        assert (item["tz"], item["days"]) == ("Asia/Seoul", "weekdays")
        assert (item["start"], item["end"]) == (start.strftime("%H:%M"), end.strftime("%H:%M"))
        hour, minute = (int(part) for part in item["start"].split(":"))
        assert in_blackout(_at(8, hour, minute)) is True
    assert main(["--print-windows"]) == 0
    assert json.loads(capsys.readouterr().out) == payload


def test_windows_payload_rejects_unnamed_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(window, "BLACKOUT_NAMES", ("only_one",))
    with pytest.raises(ValueError, match="BLACKOUT_NAMES"):
        window.windows_payload()
