"""Shared assembly of the production research pipeline context for CLI, decide and scratch callers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

from src.config.runtime import RuntimeConfig, load_runtime_config
from src.core.market_rules import load_krx_market_rules
from src.core.time import KRX_TZ
from src.data.dataset_registry import DatasetRegistry
from src.data.datasets import read_dataset
from src.data.research_protocol import WindowGuard, load_research_protocol
from src.data.runtime import DataRuntime, resolve_data_runtime
from src.research.cube import CubeInputs, ResearchCube, build_research_cube, load_research_cube, panel_axes
from src.research.hedge import hedge_inputs_from_frame
from src.research.ledger_bridge import cash_returns_from_frame, engine_costs, run_ledger
from src.research.pipeline import Pipeline, PipelineContext
from src.research.registry import RunRegistry

__all__ = [
    "MIN_TAIL_SESSIONS",
    "ResolvedContext",
    "build_pipeline_context",
    "cube_inputs",
]

MIN_TAIL_SESSIONS: Final[int] = 700


@dataclass(frozen=True, slots=True)
class ResolvedContext:
    pipeline: Pipeline
    context: PipelineContext
    cube: ResearchCube
    inputs: CubeInputs
    runtime: DataRuntime


_CUBE_KINDS: Final[tuple[str, ...]] = (
    "market_panel",
    "dividend_events",
    "financial_facts",
    "investor_flow",
    "earnings_releases",
)
_DECIDE_ONLY_KINDS: Final[frozenset[str]] = frozenset({"financial_facts", "investor_flow", "earnings_releases"})


def cube_inputs(runtime: DataRuntime, runtime_config: RuntimeConfig, registry: DatasetRegistry) -> CubeInputs:
    """Bind the registered upstream datasets and cost constants that fully determine a research cube."""
    return _cube_inputs(runtime, runtime_config, {kind: registry.require(kind) for kind in _CUBE_KINDS})


def _cube_inputs(runtime: DataRuntime, runtime_config: RuntimeConfig, ids: Mapping[str, str]) -> CubeInputs:
    gold = runtime.workspace.gold_root
    silver = runtime.workspace.silver_root
    return CubeInputs(
        market_panel=gold / ids["market_panel"],
        dividend_events=silver / ids["dividend_events"],
        financial_facts=silver / ids["financial_facts"],
        investor_flow=silver / ids["investor_flow"],
        earnings_releases=silver / ids["earnings_releases"],
        market_rules=load_krx_market_rules(runtime_config.market_rules),
        dividend_withholding_rate=engine_costs(runtime_config.engine).dividend_withholding_rate,
    )


def _registered_ids(registry: DatasetRegistry) -> dict[str, str]:
    # One read per kind: the cube inputs and the run identity must name the same dataset versions.
    ids = {kind: registry.require(kind) for kind in (*_CUBE_KINDS, "hedge_series", "cash_series")}
    trend_id = registry.current("trend_series")
    if trend_id is not None:
        ids["trend_series"] = trend_id
    return ids


def _dataset_ids(ids: Mapping[str, str], *, decide: bool) -> dict[str, str]:
    return {kind: dataset_id for kind, dataset_id in ids.items() if decide or kind not in _DECIDE_ONLY_KINDS}


def build_pipeline_context(  # pragma: no cover - needs real datasets
    *,
    data_root: Path | None = None,
    scope_config: Path | None = None,
    tail_sessions: int | None = None,
) -> ResolvedContext:
    """Return the production pipeline context; ``tail_sessions`` selects decide-mode tail cube (>= 700)."""
    if tail_sessions is not None and tail_sessions < MIN_TAIL_SESSIONS:
        raise ValueError(f"--tail-sessions must be >= {MIN_TAIL_SESSIONS}, got {tail_sessions}")
    runtime_config = load_runtime_config()
    runtime = resolve_data_runtime(scope_config=scope_config, data_root=data_root, runtime_config=runtime_config)
    protocol = load_research_protocol(runtime_config.research_protocol, runtime.scope)
    registry = DatasetRegistry(runtime.workspace.state_root)
    registered = _registered_ids(registry)
    inputs = _cube_inputs(runtime, runtime_config, registered)
    dataset_ids = _dataset_ids(registered, decide=tail_sessions is not None)
    state_root = runtime.workspace.state_root
    market_cache = state_root / "research" / "market_cache"
    if tail_sessions is None:
        cube = load_research_cube(inputs, cache_root=state_root / "research" / "cube")
    else:
        panel_sessions = list(panel_axes(inputs.market_panel)[0])
        first_session = panel_sessions[max(0, len(panel_sessions) - tail_sessions)]
        cube = build_research_cube(inputs, first_session=first_session, market_cache_root=market_cache)
    run_registry = RunRegistry(state_root / "research" / "runs")
    guard = WindowGuard(protocol=protocol, last_session=cube.sessions[-1])
    silver = runtime.workspace.silver_root
    sessions = list(cube.sessions)
    dividends = read_dataset(silver / dataset_ids["dividend_events"]).collect()
    hedge_inputs = hedge_inputs_from_frame(
        read_dataset(silver / dataset_ids["hedge_series"]).collect(), sessions=sessions
    )
    cash_returns = cash_returns_from_frame(
        read_dataset(silver / dataset_ids["cash_series"]).collect(), sessions=sessions
    )
    trend_id = dataset_ids.get("trend_series")
    trend_inputs = (
        hedge_inputs_from_frame(read_dataset(silver / trend_id).collect(), sessions=sessions)
        if trend_id is not None
        else None
    )
    context = PipelineContext(
        protocol=protocol,
        cube=cube,
        registry=run_registry,
        guard=guard,
        panel_dir=runtime.workspace.gold_root / dataset_ids["market_panel"],
        dividends=dividends,
        hedge_inputs=hedge_inputs,
        rules=inputs.market_rules,
        engine_config_path=runtime_config.engine,
        market_cache_root=market_cache,
        reports_root=state_root / "research" / "reports",
        scores_root=state_root / "research" / "scores",
        ledger_runner=run_ledger,
        now=lambda: datetime.now(KRX_TZ),
        dataset_ids=dataset_ids,
        cash_returns=cash_returns,
        trend_inputs=trend_inputs,
    )
    return ResolvedContext(pipeline=Pipeline(context), context=context, cube=cube, inputs=inputs, runtime=runtime)
