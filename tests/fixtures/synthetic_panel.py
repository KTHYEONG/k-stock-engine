"""Shared synthetic panel and research-cube helpers for strategy/simulator tests."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from src.data.market_panel import _EXITS_SCHEMA
from src.research.cube import ResearchCube
from tests.fixtures import publish_fixture_dataset, write_fixture_partition

_PANEL_SCHEMA: dict[str, Any] = {
    "session": pl.Date,
    "instrument_id": pl.String,
    "market": pl.String,
    "open": pl.Int64,
    "high": pl.Int64,
    "low": pl.Int64,
    "close": pl.Int64,
    "base_price": pl.Int64,
    "volume": pl.Int64,
    "tick_size": pl.Int64,
    "upper_limit": pl.Int64,
    "lower_limit": pl.Int64,
    "sell_tax_rate": pl.Float64,
    "adtv20": pl.Float64,
    "ret_vol60": pl.Float64,
    "share_factor": pl.Float64,
    "eligible": pl.Boolean,
    "open_at_upper": pl.Boolean,
    "open_at_lower": pl.Boolean,
    "entry_blocked": pl.Boolean,
}

__all__ = ["synthetic_cube", "synthetic_hedge_inputs", "synthetic_panel_row", "synthetic_sessions", "write_synthetic_panel"]


def synthetic_sessions(n: int, start: date = date(2020, 1, 6)) -> list[date]:
    """Consecutive calendar sessions for synthetic tests."""
    return [start + timedelta(days=i) for i in range(n)]


def synthetic_panel_row(session: date, instrument_id: str, **overrides: Any) -> dict[str, Any]:
    """One Gold-panel row with liquid defaults."""
    row: dict[str, Any] = {
        "session": session,
        "instrument_id": instrument_id,
        "market": "KOSPI",
        "open": 10000,
        "high": 10100,
        "low": 9900,
        "close": 10000,
        "base_price": 10000,
        "volume": 100000,
        "tick_size": 1,
        "upper_limit": 13000,
        "lower_limit": 7000,
        "sell_tax_rate": 0.0,
        "adtv20": 1_000_000_000_000.0,
        "ret_vol60": 0.02,
        "share_factor": 1.0,
        "eligible": True,
        "open_at_upper": False,
        "open_at_lower": False,
        "entry_blocked": False,
    }
    row.update(overrides)
    return row


def _panel_partitions(rows: list[dict[str, Any]]) -> dict[str, pl.DataFrame]:
    by_year: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        session = row["session"]
        assert isinstance(session, date)
        by_year.setdefault(session.year, []).append(row)
    return {
        f"year={year}/part.parquet": pl.DataFrame(by_year[year], schema=_PANEL_SCHEMA) for year in sorted(by_year)
    }


def rewrite_synthetic_panel(panel: Path, rows: list[dict[str, Any]]) -> Path:
    """Replace the year partitions of a published panel in place, re-sealing its manifest."""
    for relative_path, frame in _panel_partitions(rows).items():
        write_fixture_partition(panel, relative_path, frame)
    return panel


def write_synthetic_panel(root: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    """Publish a current-schema Gold ``market_panel`` dataset; ``name`` only labels its identity."""
    partitions = _panel_partitions(rows)
    # The panel builder always lists the exit companion, empty when nothing exits.
    partitions["instrument_exits.parquet"] = pl.DataFrame([], schema=_EXITS_SCHEMA)
    return publish_fixture_dataset(root, "market_panel", partitions, layer="gold", label=name).path


def synthetic_cube(
    sessions: list[date],
    instrument_ids: list[str],
    *,
    close: float = 10000.0,
    ret_on: float = 0.0,
    ret_id: float = 0.0,
    adtv20: float = 1_000_000_000_000.0,
    vol60: float = 0.02,
    tick: float = 1.0,
) -> ResearchCube:
    """Minimal research cube with flat prices and controllable returns."""
    n_s, n_n = len(sessions), len(instrument_ids)
    shape = (n_s, n_n)
    ones_b = np.ones(shape, dtype=bool)
    zeros_b = np.zeros(shape, dtype=bool)
    arrays: dict[str, NDArray[Any]] = {
        "present": ones_b,
        "eligible": ones_b,
        "entry_blocked": zeros_b,
        "open_at_upper": zeros_b,
        "open_at_lower": zeros_b,
        "traded": ones_b,
        "volume": np.full(shape, 100000.0),
        "open": np.full(shape, close),
        "close": np.full(shape, close),
        "base_price": np.full(shape, close),
        "market_cap": np.full(shape, 1e12),
        "adtv20": np.full(shape, adtv20),
        "ret_vol60": np.full(shape, vol60),
        "tick_at_open": np.full(shape, tick),
        "sell_tax_rate": np.zeros(shape),
        "r_on": np.full(shape, ret_on),
        "r_id": np.full(shape, ret_id),
        "div_ret": np.zeros(shape),
        "ret_cc": np.zeros(shape),
    }
    return ResearchCube.from_arrays(
        cube_id="research_cube_0123456789abcdef",
        sessions=list(sessions),
        instrument_ids=list(instrument_ids),
        arrays=arrays,
        exit_at=np.full(n_n, -1, dtype=np.int64),
        exit_halted=np.zeros(n_n, dtype=np.bool_),
    )


def synthetic_hedge_inputs(
    sessions: list[date],
    *,
    index_level: float = 1500.0,
    inverse_close: float = 8000.0,
) -> Any:
    """Flat synthetic hedge series with one lead session before the run window."""
    from datetime import timedelta

    from src.research.hedge import HedgeInputs

    lead = sessions[0] - timedelta(days=1)
    full = [lead, *sessions]
    n = len(full)
    return HedgeInputs(
        sessions=tuple(full),
        index_level=np.full(n, float(index_level), dtype=np.float64),
        inverse_close=np.full(n, float(inverse_close), dtype=np.float64),
    )
