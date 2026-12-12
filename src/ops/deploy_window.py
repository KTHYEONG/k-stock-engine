"""Deploy blackout gate for VPS releases on weekday mornings and evenings."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from datetime import datetime
from datetime import time as _time
from typing import Final

from src.core.time import KRX_TZ

__all__ = ["BLACKOUTS", "BLACKOUT_NAMES", "PROJECT", "in_blackout", "main", "windows_payload"]

BLACKOUTS: Final[tuple[tuple[_time, _time], ...]] = (
    (_time(8, 20), _time(9, 10)),
    (_time(18, 20), _time(21, 50)),
    (_time(8, 50), _time(9, 40)),
    (_time(15, 10), _time(15, 43)),
)

# Names published to the shared host window calendar (contract C3), aligned with BLACKOUTS by position.
BLACKOUT_NAMES: Final[tuple[str, ...]] = ("morning_seal", "evening_collect", "market_open", "market_close")
PROJECT: Final = "k-stock-engine"
_CALENDAR_TZ: Final = "Asia/Seoul"
_CALENDAR_DAYS: Final = "weekdays"

BLACKOUT_EXIT: Final = 3
_WAIT_POLL_S: Final = 30.0


def in_blackout(moment: datetime) -> bool:
    """True inside a weekday deploy blackout window (half-open, Asia/Seoul)."""
    local = moment if moment.tzinfo is not None else moment.replace(tzinfo=KRX_TZ)
    local = local.astimezone(KRX_TZ)
    if local.weekday() >= 5:
        return False
    mark = local.time()
    return any(start <= mark < end for start, end in BLACKOUTS)


def windows_payload() -> dict[str, object]:
    """The project's deploy-critical windows in the shared calendar format (contract C3): half-open, weekdays."""
    if len(BLACKOUT_NAMES) != len(BLACKOUTS):
        raise ValueError("BLACKOUT_NAMES must name every BLACKOUTS window")
    return {
        "project": PROJECT,
        "windows": [
            {"name": name, "tz": _CALENDAR_TZ, "days": _CALENDAR_DAYS,
             "start": start.strftime("%H:%M"), "end": end.strftime("%H:%M")}
            for name, (start, end) in zip(BLACKOUT_NAMES, BLACKOUTS, strict=True)
        ],
    }


def _wait_until_clear(now: Callable[[], datetime], sleep: Callable[[float], None]) -> None:
    while in_blackout(now()):
        sleep(_WAIT_POLL_S)


def main(argv: list[str] | None = None) -> int:
    """Exit 0 when deploys may proceed, 3 inside a blackout; --wait blocks until clear; --print-windows emits C3 JSON."""
    parser = argparse.ArgumentParser(prog="src.ops.deploy_window")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--print-windows", action="store_true", help="print the shared window calendar JSON")
    args = parser.parse_args(argv)
    if args.print_windows:
        sys.stdout.write(json.dumps(windows_payload(), sort_keys=True) + "\n")
        return 0
    if args.wait:
        _wait_until_clear(lambda: datetime.now(KRX_TZ), time.sleep)
        return 0
    return BLACKOUT_EXIT if in_blackout(datetime.now(KRX_TZ)) else 0


if __name__ == "__main__":  # pragma: no cover - entrypoint glue
    raise SystemExit(main(sys.argv[1:]))
