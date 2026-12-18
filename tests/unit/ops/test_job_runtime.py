"""SIGTERM termination and process-age invariants for scheduled job entrypoints."""

from __future__ import annotations

import logging
import os
import signal
from collections.abc import Iterator
from pathlib import Path

import pytest

import src.ops.job_runtime as job_runtime
from src.ops.job_runtime import (
    JOB_LOG_FORMAT,
    JobTerminated,
    configure_job_logging,
    install_termination_handler,
    process_age_s,
)


@pytest.fixture
def restore_sigterm() -> Iterator[None]:
    previous = signal.getsignal(signal.SIGTERM)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_sigterm_raises_job_terminated(restore_sigterm: None) -> None:
    install_termination_handler()
    with pytest.raises(JobTerminated) as caught:
        os.kill(os.getpid(), signal.SIGTERM)
    assert caught.value.signal_name == "SIGTERM"
    assert caught.value.signum == signal.SIGTERM


def test_job_terminated_escapes_except_exception() -> None:
    swallowed: list[str] = []

    def _broad_catch() -> None:
        try:
            raise JobTerminated(signal.SIGTERM)
        except Exception:  # the job-level pattern that must not swallow termination
            swallowed.append("caught")

    with pytest.raises(JobTerminated):
        _broad_catch()
    assert swallowed == []


def test_process_age_is_small_positive_or_none() -> None:
    value = process_age_s()
    assert value is None or 0 <= value < 3600


def test_process_age_none_when_proc_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def _missing(self: Path, *args: object, **kwargs: object) -> str:
        raise OSError("no proc")

    monkeypatch.setattr(Path, "read_text", _missing)
    assert process_age_s() is None


def test_configure_job_logging_uses_level_format(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, object] = {}

    def _spy(**kwargs: object) -> None:
        calls.update(kwargs)

    monkeypatch.setattr(job_runtime.logging, "basicConfig", _spy)
    configure_job_logging()
    assert calls == {"level": logging.INFO, "format": JOB_LOG_FORMAT}
    assert "%(levelname)s" in JOB_LOG_FORMAT
