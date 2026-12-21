"""Standard research evaluation entry point: production pipeline evaluation, champion comparison, lab parity.

``compare`` is advisory and never writes the champion store; promotion stays with ``src.research challenge`` and ``promote``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from src.config.runtime import load_runtime_config
from src.research.champion import ChallengeDecision, ChampionStore, decide_challenge, with_seeds
from src.research.context import build_pipeline_context
from src.research.evaluation import EvaluationPolicy
from src.research.pipeline import (
    EvaluationRun,
    Pipeline,
    StrategySpec,
    load_strategy_spec,
    strategy_spec_from_canonical_json,
)

__all__ = [
    "ExploratoryComparison",
    "LabParity",
    "Stream",
    "compare",
    "evaluate",
    "lab_parity",
    "load_spec",
    "open_pipeline",
]

SpecLike = StrategySpec | Path | str
Stream = Literal["base", "stress_slippage", "stress_delay"]
_STREAMS: Final[tuple[str, ...]] = ("base", "stress_slippage", "stress_delay")


@dataclass(frozen=True, slots=True)
class ExploratoryComparison:
    decision: ChallengeDecision
    candidate: EvaluationRun
    baseline: EvaluationRun


@dataclass(frozen=True, slots=True)
class LabParity:
    sessions: int
    max_abs_diff: float
    mean_diff: float
    passed: bool


def open_pipeline(*, data_root: Path | None = None, scope_config: Path | None = None) -> Pipeline:
    """Return the production research pipeline (research mode, full cube) for the given runtime roots."""
    return build_pipeline_context(
        data_root=data_root, scope_config=scope_config
    ).pipeline  # pragma: no cover - real datasets


def load_spec(spec: SpecLike) -> StrategySpec:
    """Pass a ``StrategySpec`` through; load a TOML path or string with the production futures constants."""
    if isinstance(spec, StrategySpec):
        return spec
    return load_strategy_spec(Path(spec), futures_constants=load_runtime_config().futures_constants)


def evaluate(
    spec: SpecLike,
    *,
    pipeline: Pipeline | None = None,
    capital_krw: int | None = None,
    data_root: Path | None = None,
    scope_config: Path | None = None,
) -> EvaluationRun:
    """Evaluate one spec on the production pipeline; records a run in the trial log as ``Pipeline.evaluate`` does."""
    active = pipeline if pipeline is not None else open_pipeline(data_root=data_root, scope_config=scope_config)
    return active.evaluate(load_spec(spec), capital_krw=capital_krw)


def compare(
    candidate: SpecLike,
    *,
    baseline: SpecLike | None = None,
    neighbors: Sequence[SpecLike] = (),
    pipeline: Pipeline | None = None,
    data_root: Path | None = None,
    scope_config: Path | None = None,
) -> ExploratoryComparison:
    """Compare a candidate with the baseline (default: stored champion) using the official promotion rule.

    Read-only on the champion store; the returned decision is advisory and is never saved or promoted here.
    """
    active = pipeline if pipeline is not None else open_pipeline(data_root=data_root, scope_config=scope_config)
    store = _champion_store(active)
    protocol = active._ctx.protocol
    policy = EvaluationPolicy.model_validate(protocol.evaluation.model_dump())
    baseline_spec = _baseline_spec(store, baseline)
    candidate_spec = load_spec(candidate)
    candidate_run = active.evaluate(candidate_spec)
    baseline_run = active.evaluate(with_seeds(baseline_spec, tuple(protocol.champion.champion_seeds)))
    neighbor_runs = tuple(active.evaluate(load_spec(neighbor)) for neighbor in neighbors)
    prior_decisions = sum(1 for d in store.decisions() if d.champion_hash == baseline_spec.spec_hash)
    decision = decide_challenge(
        challenger=candidate_run,
        champion=baseline_run,
        neighbors=neighbor_runs,
        challenger_spec=candidate_spec,
        champion_spec=baseline_spec,
        protocol=protocol,
        policy=policy,
        prior_decisions=prior_decisions,
    )
    return ExploratoryComparison(decision=decision, candidate=candidate_run, baseline=baseline_run)


def lab_parity(
    lab_sessions: Sequence[date],
    lab_log_returns: Sequence[float] | NDArray[np.float64],
    reference: EvaluationRun,
    *,
    stream: Stream = "base",
    atol: float = 1e-9,
) -> LabParity:
    """Compare a lab's daily log returns with one reference evidence stream; ``passed`` iff max|diff| <= atol."""
    if stream not in _STREAMS:
        raise ValueError(f"unknown stream {stream!r}; expected one of {_STREAMS}")
    if not math.isfinite(atol) or atol < 0.0:
        raise ValueError(f"atol must be finite and non-negative, got {atol}")
    if tuple(lab_sessions) != tuple(reference.evidence.sessions):
        raise ValueError("lab sessions do not match the reference evaluation sessions")
    lab = np.asarray(lab_log_returns, dtype=np.float64)
    if not np.all(np.isfinite(lab)):
        raise ValueError("lab log returns must be finite")
    ref = np.asarray(getattr(reference.evidence, stream).log_returns, dtype=np.float64)
    if lab.ndim != 1 or lab.shape != ref.shape:
        raise ValueError(f"lab returns shape {lab.shape} differs from reference shape {ref.shape}")
    diff = lab - ref
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    return LabParity(
        sessions=len(lab_sessions),
        max_abs_diff=max_abs,
        mean_diff=float(np.mean(diff)) if diff.size else 0.0,
        passed=max_abs <= atol,
    )


def _champion_store(pipeline: Pipeline) -> ChampionStore:
    # The store follows the pipeline's own state root so a passed-in pipeline is never compared with another
    # lake's champion; reports_root is <state_root>/research/reports (src/research/context.py).
    return ChampionStore(Path(pipeline._ctx.reports_root).parent / "champion")


def _baseline_spec(store: ChampionStore, baseline: SpecLike | None) -> StrategySpec:
    if baseline is not None:
        return load_spec(baseline)
    current = store.current()
    if current is None:
        raise ValueError("no champion: pass baseline=")
    return strategy_spec_from_canonical_json(current.spec_json)
