"""Process-level runtime shared by scheduled operations entrypoints: log format, SIGTERM, process age."""

from __future__ import annotations

import logging
import os
import signal
from pathlib import Path
from types import FrameType
from typing import Final

__all__ = [
    "JOB_LOG_FORMAT",
    "JobTerminated",
    "configure_job_logging",
    "install_termination_handler",
    "process_age_s",
]

JOB_LOG_FORMAT: Final = "%(asctime)s %(levelname)s %(message)s"

_PROC_SELF_STAT: Final = Path("/proc/self/stat")
_PROC_UPTIME: Final = Path("/proc/uptime")
_STARTTIME_INDEX: Final = 19  # field 22 counted from the field after the ")" that closes the command name
_AGE_DECIMALS: Final = 1


class JobTerminated(BaseException):
    """Raised by the SIGTERM handler; a BaseException so job-level ``except Exception`` cannot swallow it."""

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum
        self.signal_name = signal.Signals(signum).name


def configure_job_logging() -> None:
    logging.basicConfig(level=logging.INFO, format=JOB_LOG_FORMAT)


def _raise_terminated(signum: int, _frame: FrameType | None) -> None:
    raise JobTerminated(signum)


def install_termination_handler() -> None:
    """Route SIGTERM to ``JobTerminated``; must run on the main thread."""
    signal.signal(signal.SIGTERM, _raise_terminated)


def process_age_s() -> float | None:
    """Seconds since this process started, or None where ``/proc`` is unavailable."""
    try:
        stat_fields = _PROC_SELF_STAT.read_text(encoding="ascii").rsplit(")", 1)[1].split()
        start_ticks = int(stat_fields[_STARTTIME_INDEX])
        uptime_s = float(_PROC_UPTIME.read_text(encoding="ascii").split()[0])
    except (OSError, ValueError, IndexError):
        return None
    age = uptime_s - start_ticks / os.sysconf("SC_CLK_TCK")
    return round(max(0.0, age), _AGE_DECIMALS)
