from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config.runtime import load_runtime_config
from src.research.context import MIN_TAIL_SESSIONS, _dataset_ids, _registered_ids, build_pipeline_context, cube_inputs


class _Registry:
    def __init__(self, ids: dict[str, str]) -> None:
        self._ids = ids

    def require(self, kind: str) -> str:
        return self._ids[kind]


def test_build_pipeline_context_rejects_short_tail_before_io(tmp_path: Path) -> None:
    data_root = tmp_path / "missing_root"
    with pytest.raises(ValueError, match=">= 700"):
        build_pipeline_context(data_root=data_root, tail_sessions=MIN_TAIL_SESSIONS - 1)
    assert not data_root.exists()


def test_cube_inputs_paths_and_rate(tmp_path: Path) -> None:
    config = load_runtime_config(create_directories=False)
    gold = tmp_path / "gold"
    silver = tmp_path / "silver"
    runtime = SimpleNamespace(workspace=SimpleNamespace(gold_root=gold, silver_root=silver))
    registry = _Registry(
        {
            "market_panel": "mp_1",
            "dividend_events": "dv_1",
            "financial_facts": "ff_1",
            "investor_flow": "if_1",
            "earnings_releases": "er_1",
        }
    )
    inputs = cube_inputs(runtime, config, registry)
    assert inputs.market_panel == gold / "mp_1"
    assert inputs.dividend_events == silver / "dv_1"
    assert inputs.financial_facts == silver / "ff_1"
    assert inputs.investor_flow == silver / "if_1"
    assert inputs.earnings_releases == silver / "er_1"
    assert inputs.dividend_withholding_rate == Decimal("0.154")


class _FullRegistry(_Registry):
    def __init__(self, trend: str | None) -> None:
        super().__init__(
            {
                "market_panel": "mp_1",
                "dividend_events": "dv_1",
                "financial_facts": "ff_1",
                "investor_flow": "if_1",
                "earnings_releases": "er_1",
                "hedge_series": "hs_1",
                "cash_series": "cs_1",
            }
        )
        self._trend = trend

    def current(self, kind: str) -> str | None:
        return self._trend


def test_dataset_ids_research_mode_omits_decide_only_datasets() -> None:
    ids = _dataset_ids(_registered_ids(_FullRegistry(trend=None)), decide=False)
    assert list(ids) == ["market_panel", "dividend_events", "hedge_series", "cash_series"]


def test_dataset_ids_decide_mode_adds_trend_when_registered() -> None:
    ids = _dataset_ids(_registered_ids(_FullRegistry(trend="ts_1")), decide=True)
    assert list(ids) == [
        "market_panel",
        "dividend_events",
        "financial_facts",
        "investor_flow",
        "earnings_releases",
        "hedge_series",
        "cash_series",
        "trend_series",
    ]
    assert ids["trend_series"] == "ts_1"


class _CountingRegistry(_FullRegistry):
    def __init__(self) -> None:
        super().__init__(trend="ts_1")
        self.reads: dict[str, int] = {}

    def require(self, kind: str) -> str:
        self.reads[kind] = self.reads.get(kind, 0) + 1
        return super().require(kind)


def test_registered_ids_reads_each_kind_once() -> None:
    registry = _CountingRegistry()
    _registered_ids(registry)
    assert registry.reads == {
        "market_panel": 1,
        "dividend_events": 1,
        "financial_facts": 1,
        "investor_flow": 1,
        "earnings_releases": 1,
        "hedge_series": 1,
        "cash_series": 1,
    }
