"""Standard research evaluation facade: production evaluation, advisory comparison, lab parity."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.research import cli as cli_module
from src.research import eval_api
from src.research.champion import ChampionStore, _paired_risk_delta, with_seeds
from src.research.evaluation import ScreenCard
from src.research.pipeline import EvaluationRun, ScreenRun, StrategySpec
from tests.unit.research.test_champion import (
    _SPY,
    _decide,
    _evidence,
    _policy,
    _protocol,
    _run,
    _sessions,
    _spec,
    _store_with_champion,
)


def _screen_run(
    spec: StrategySpec, sessions: list[date], *, drift: float, noise: float = 0.0, seed: int = 0
) -> ScreenRun:
    evidence = _evidence(sessions, drift=drift, noise=noise, seed=seed)
    card = ScreenCard(
        spec_hash=spec.spec_hash,
        screen_id=f"screen-{spec.spec_hash[:12]}",
        run_id=f"run-{spec.spec_hash[:12]}",
        start=sessions[0],
        end=sessions[-1],
        objective_j=float(drift) * _SPY,
        objective_stream="stress_slippage",
        guards=(),
        metrics={"g": float(drift) * _SPY, "mdd": -0.1},
        yearly_growth={sessions[0].year: float(drift) * _SPY},
    )
    return ScreenRun(
        card=card,
        sessions=tuple(sessions),
        base=evidence.base,
        stress_slippage=evidence.stress_slippage,
        stress_delay=evidence.stress_delay,
    )


class _FakePipeline:
    def __init__(self, sessions: list[date], drifts: dict[str, float] | None = None) -> None:
        self._ctx = SimpleNamespace(protocol=_protocol())
        self._sessions = sessions
        self._drifts = drifts or {}
        self.calls: list[tuple[StrategySpec, int | None]] = []

    def evaluate(self, spec: StrategySpec, *, capital_krw: int | None = None) -> EvaluationRun:
        self.calls.append((spec, capital_krw))
        return _run(spec, self._sessions, drift=self._drifts.get(spec.spec_hash, 0.0012))

    def screen(self, spec: StrategySpec, *, capital_krw: int | None = None) -> ScreenRun:
        self.calls.append((spec, capital_krw))
        return _screen_run(spec, self._sessions, drift=self._drifts.get(spec.spec_hash, 0.0012))


class _ScreenMap(_FakePipeline):
    def __init__(self, sessions: list[date], runs: dict[str, ScreenRun]) -> None:
        super().__init__(sessions)
        self._runs = runs

    def screen(self, spec: StrategySpec, *, capital_krw: int | None = None) -> ScreenRun:
        return self._runs[spec.spec_hash]


def _patch_store(monkeypatch: pytest.MonkeyPatch, store: ChampionStore) -> None:
    monkeypatch.setattr(eval_api, "_champion_store", lambda pipeline: store)


def _snapshot(store: ChampionStore, root: Path) -> tuple[Any, ...]:
    files = sorted(
        p.relative_to(root).as_posix() + ":" + p.read_text(encoding="utf-8") for p in root.rglob("*") if p.is_file()
    )
    return tuple(files), store.decisions()


def test_evaluate_passes_spec_and_capital() -> None:
    sessions = _sessions()
    spec = _spec(policy={"n": 20})
    expected = _run(spec, sessions, drift=0.001)

    class _Recorder(_FakePipeline):
        def evaluate(self, got: StrategySpec, *, capital_krw: int | None = None) -> EvaluationRun:
            assert got is spec
            assert capital_krw == 5
            return expected

    assert eval_api.evaluate(spec, pipeline=_Recorder(sessions), capital_krw=5) is expected


def test_compare_does_not_save_decisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, champion_spec, champion_run, _ = _store_with_champion(tmp_path)
    sessions = _sessions()
    candidate = _spec(policy={"n": 30})
    saved = _decide(
        challenger=_run(candidate, sessions, drift=0.0009),
        champion=champion_run,
        challenger_spec=candidate,
        champion_spec=champion_spec,
    )
    store.save_decision(saved)
    _patch_store(monkeypatch, store)
    root = tmp_path / "champion"
    before = _snapshot(store, root)

    eval_api.compare(candidate, pipeline=_FakePipeline(sessions, {champion_spec.spec_hash: 0.0008}), data_root=tmp_path)

    assert _snapshot(store, root) == before


def test_compare_counts_prior_decisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, champion_spec, champion_run, _ = _store_with_champion(tmp_path)
    sessions = _sessions()
    candidate = _spec(policy={"n": 30})
    candidate_run = _run(candidate, sessions, drift=0.0012)
    for prior in (0, 1):
        store.save_decision(
            _decide(
                challenger=candidate_run,
                champion=champion_run,
                challenger_spec=candidate,
                champion_spec=champion_spec,
                prior_decisions=prior,
            )
        )
    _patch_store(monkeypatch, store)

    result = eval_api.compare(
        candidate, pipeline=_FakePipeline(sessions, {champion_spec.spec_hash: 0.0008}), data_root=tmp_path
    )

    assert result.decision.prior_decisions == 2
    expected = _decide(
        challenger=candidate_run,
        champion=champion_run,
        challenger_spec=candidate,
        champion_spec=champion_spec,
        prior_decisions=2,
    )
    assert result.decision.alpha_effective == pytest.approx(expected.alpha_effective)


def test_compare_matches_cli_challenge_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, champion_spec, champion_run, _ = _store_with_champion(tmp_path)
    sessions = _sessions()
    candidate = _spec(policy={"n": 30})
    neighbor = _spec(policy={"n": 25})
    drifts = {champion_spec.spec_hash: 0.0008, candidate.spec_hash: 0.0012, neighbor.spec_hash: 0.0011}
    specs = {"candidate": candidate, "neighbor": neighbor}
    _patch_store(monkeypatch, store)

    api = eval_api.compare(
        candidate, neighbors=[neighbor], pipeline=_FakePipeline(sessions, drifts), data_root=tmp_path
    )
    assert store.decisions() == ()

    monkeypatch.setattr(cli_module, "_champion_store", lambda args: store)
    monkeypatch.setattr(cli_module, "_pipeline_for", lambda args: _FakePipeline(sessions, drifts))
    monkeypatch.setattr(cli_module, "_load_spec", lambda path: specs[str(path)])
    monkeypatch.setattr(cli_module, "_require_champion_file_synced", lambda *a, **k: None)
    args = SimpleNamespace(spec="candidate", neighbors=["neighbor"], scope_config=None, data_root=tmp_path)
    cli_module._run_challenge(args)

    saved = store.decisions()
    assert len(saved) == 1
    assert saved[0].digest == api.decision.digest


def test_compare_without_champion_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_store(monkeypatch, ChampionStore(tmp_path / "champion"))
    with pytest.raises(ValueError, match="baseline"):
        eval_api.compare(_spec(policy={"n": 30}), pipeline=_FakePipeline(_sessions()), data_root=tmp_path)


def test_compare_explicit_baseline_skips_store_champion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_store(monkeypatch, ChampionStore(tmp_path / "champion"))
    candidate = _spec(policy={"n": 30})
    baseline = _spec(policy={"n": 20})

    result = eval_api.compare(candidate, baseline=baseline, pipeline=_FakePipeline(_sessions()), data_root=tmp_path)

    assert result.decision.champion_hash == baseline.spec_hash
    assert result.baseline.report.spec_hash == with_seeds(baseline, ()).spec_hash


def test_lab_parity_identical_passes() -> None:
    sessions = _sessions()
    reference = _run(_spec(policy={"n": 20}), sessions, drift=0.0008)

    parity = eval_api.lab_parity(sessions, reference.evidence.base.log_returns, reference)

    assert parity.passed
    assert parity.max_abs_diff == 0.0
    assert parity.sessions == len(sessions)


def test_lab_parity_detects_drift() -> None:
    sessions = _sessions()
    reference = _run(_spec(policy={"n": 20}), sessions, drift=0.0008)
    lab = np.array(reference.evidence.base.log_returns, copy=True)
    lab[5] += 1e-6

    parity = eval_api.lab_parity(sessions, lab, reference)

    assert not parity.passed
    assert parity.max_abs_diff == pytest.approx(1e-6)


def test_lab_parity_rejects_session_mismatch_nan_and_bad_atol() -> None:
    sessions = _sessions()
    reference = _run(_spec(policy={"n": 20}), sessions, drift=0.0008)
    values = np.asarray(reference.evidence.base.log_returns, copy=True)
    shifted = [*sessions[1:], date(2030, 1, 1)]
    nan_values = values.copy()
    nan_values[3] = np.nan

    with pytest.raises(ValueError, match="sessions"):
        eval_api.lab_parity(shifted, values, reference)
    with pytest.raises(ValueError, match="finite"):
        eval_api.lab_parity(sessions, nan_values, reference)
    with pytest.raises(ValueError, match="atol"):
        eval_api.lab_parity(sessions, values, reference, atol=-1.0)
    with pytest.raises(ValueError, match="atol"):
        eval_api.lab_parity(sessions, values, reference, atol=float("nan"))


def test_lab_parity_rejects_length_mismatch_and_unknown_stream() -> None:
    sessions = _sessions()
    reference = _run(_spec(policy={"n": 20}), sessions, drift=0.0008)
    values = np.asarray(reference.evidence.base.log_returns, copy=True)

    with pytest.raises(ValueError, match="shape"):
        eval_api.lab_parity(sessions, values[:-1], reference)
    with pytest.raises(ValueError, match="shape"):
        eval_api.lab_parity(sessions, 0.0, reference)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown stream"):
        eval_api.lab_parity(sessions, values, reference, stream="cost_grid")  # type: ignore[arg-type]


def test_load_spec_reads_toml_path(tmp_path: Path) -> None:
    from tests.unit.research.test_cli import _write_spec

    path = _write_spec(tmp_path / "candidate.toml", n=2)
    assert eval_api.load_spec(path).spec_hash == eval_api.load_spec(str(path)).spec_hash
    spec = _spec(policy={"n": 20})
    assert eval_api.load_spec(spec) is spec


def test_champion_store_follows_pipeline_state_root(tmp_path: Path) -> None:
    state_root = tmp_path / "state"
    pipeline = SimpleNamespace(_ctx=SimpleNamespace(reports_root=state_root / "research" / "reports"))
    store = eval_api._champion_store(pipeline)  # type: ignore[arg-type]
    assert store._root == state_root / "research" / "champion"


def test_lab_parity_uses_requested_stream() -> None:
    sessions = _sessions()
    reference = _run(_spec(policy={"n": 20}), sessions, drift=0.0008)
    delay = np.asarray(reference.evidence.stress_delay.log_returns, copy=True)
    assert not np.allclose(delay, reference.evidence.base.log_returns)

    assert eval_api.lab_parity(sessions, delay, reference, stream="stress_delay").passed
    assert not eval_api.lab_parity(sessions, delay, reference, stream="base").passed


def test_screen_passes_spec_and_capital() -> None:
    sessions = _sessions()
    spec = _spec(policy={"n": 20})
    expected = _screen_run(spec, sessions, drift=0.001)

    class _Recorder(_FakePipeline):
        def screen(self, got: StrategySpec, *, capital_krw: int | None = None) -> ScreenRun:
            assert got is spec
            assert capital_krw == 5
            return expected

    assert eval_api.screen(spec, pipeline=_Recorder(sessions), capital_krw=5) is expected


def test_screen_compare_uses_champion_by_default_and_saves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, champion_spec, champion_run, _ = _store_with_champion(tmp_path)
    sessions = _sessions()
    candidate = _spec(policy={"n": 30})
    saved = _decide(
        challenger=_run(candidate, sessions, drift=0.0009),
        champion=champion_run,
        challenger_spec=candidate,
        champion_spec=champion_spec,
    )
    store.save_decision(saved)
    _patch_store(monkeypatch, store)
    root = tmp_path / "champion"
    before = _snapshot(store, root)

    result = eval_api.screen_compare(
        candidate, pipeline=_FakePipeline(sessions, {champion_spec.spec_hash: 0.0008}), data_root=tmp_path
    )

    assert _snapshot(store, root) == before
    expected_hash = with_seeds(champion_spec, tuple(_protocol().champion.champion_seeds)).spec_hash
    assert result.baseline.card.spec_hash == expected_hash
    assert result.stream == "stress_slippage"


def test_screen_compare_delta_matches_champion_paired_delta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sessions = _sessions()
    protocol = _protocol()
    candidate = _spec(policy={"n": 30})
    baseline = _spec(policy={"n": 20})
    cand_kw = {"drift": 0.0012, "noise": 0.002, "seed": 7}
    base_kw = {"drift": 0.0008, "noise": 0.002, "seed": 3}
    _patch_store(monkeypatch, ChampionStore(tmp_path / "champion"))
    pipeline = _ScreenMap(
        sessions,
        {
            candidate.spec_hash: _screen_run(candidate, sessions, **cand_kw),
            baseline.spec_hash: _screen_run(baseline, sessions, **base_kw),
        },
    )

    result = eval_api.screen_compare(candidate, baseline=baseline, pipeline=pipeline, data_root=tmp_path)

    expected = _paired_risk_delta(
        _run(candidate, sessions, drift=cand_kw["drift"], noise=cand_kw["noise"], seed=cand_kw["seed"]),
        _run(baseline, sessions, drift=base_kw["drift"], noise=base_kw["noise"], seed=base_kw["seed"]),
        stream="stress_slippage",
        policy=_policy(protocol),
        protocol=protocol,
        alpha=float(protocol.champion.alpha),
        horizon=int(_policy(protocol).horizon_sessions),
    )
    assert result.delta.growth == expected.growth
    assert result.delta.tail == expected.tail


def test_screen_compare_rejects_session_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sessions = _sessions()
    candidate = _spec(policy={"n": 30})
    baseline = _spec(policy={"n": 20})
    shifted = [*sessions[1:], date(2030, 1, 1)]
    _patch_store(monkeypatch, ChampionStore(tmp_path / "champion"))
    pipeline = _ScreenMap(
        sessions,
        {
            candidate.spec_hash: _screen_run(candidate, sessions, drift=0.0012),
            baseline.spec_hash: _screen_run(baseline, shifted, drift=0.0008),
        },
    )

    with pytest.raises(ValueError, match="sessions"):
        eval_api.screen_compare(candidate, baseline=baseline, pipeline=pipeline, data_root=tmp_path)


def test_lab_parity_accepts_screen_run() -> None:
    sessions = _sessions()
    reference = _screen_run(_spec(policy={"n": 20}), sessions, drift=0.0008, noise=0.002, seed=5)
    lab = np.array(reference.base.log_returns, copy=True)

    parity = eval_api.lab_parity(sessions, lab, reference)

    assert parity.passed
    assert parity.max_abs_diff == 0.0
    lab[5] += 1e-6
    assert not eval_api.lab_parity(sessions, lab, reference).passed
