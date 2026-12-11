"""Runtime path configuration invariants."""
from __future__ import annotations

from pathlib import Path

import pytest


def test_read_only_runtime_does_not_create_mutable_roots(tmp_path: Path) -> None:
    from src.config.runtime import load_runtime_config

    repo = Path(__file__).resolve().parents[3]
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    source = (repo / "config/runtime.toml").read_text()
    import tomllib

    for key, value in tomllib.loads(source).items():
        if key not in {"data_root", "logs_root"}:
            source = source.replace(f'"{value}"', f'"{repo / value}"')
    target = config_dir / "runtime.toml"
    target.write_text(source)
    config = load_runtime_config(target, create_directories=False)
    assert not config.data_root.exists()
    assert not config.logs_root.exists()
    load_runtime_config(target)
    assert config.data_root.is_dir()
    assert config.logs_root.is_dir()


@pytest.fixture(autouse=True)
def _no_strategy_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KSE_STRATEGY_STORE", raising=False)


def test_strategy_store_env_overrides_champion_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.config import load_runtime_config

    monkeypatch.setenv("KSE_STRATEGY_STORE", str(tmp_path))
    assert load_runtime_config().champion_file == tmp_path / "k-stock-engine" / "kr_swing_2019_v1" / "champion.toml"


def test_relative_strategy_store_env_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.config import ConfigError, load_runtime_config

    monkeypatch.setenv("KSE_STRATEGY_STORE", "relative/store")
    with pytest.raises(ConfigError, match="KSE_STRATEGY_STORE"):
        load_runtime_config()


def test_paths_resolve_against_repository_root_not_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.config import load_runtime_config

    monkeypatch.chdir(tmp_path)
    config = load_runtime_config()

    repo = Path(__file__).resolve().parents[3]
    assert config.repo_root == repo
    assert config.data_root == repo / "data"
    assert config.default_scope == repo / "config" / "research" / "kr_swing_2019_v1.toml"
    assert config.logs_root == repo / "logs"
    assert config.market_rules == repo / "config" / "market" / "krx_market_rules.toml"
    assert config.reference_benchmarks == repo / "config" / "data" / "reference_benchmarks.toml"
    assert config.hedge_series == repo / "config" / "data" / "hedge_series.toml"
    assert config.trend_series == repo / "config" / "data" / "trend_series.toml"
    assert config.cash_series == repo / "config" / "data" / "cash_series.toml"
    assert config.engine == repo / "config" / "backtest" / "default_engine.toml"
    assert config.futures_constants == repo / "config" / "market" / "futures.toml"
    assert config.champion_file == repo / "config" / "research" / "champion.example.toml"
    assert config.live_gate == repo / "config" / "research" / "live_gate.toml"
    for path in (
        config.data_root,
        config.default_scope,
        config.logs_root,
        config.market_rules,
        config.reference_benchmarks,
        config.hedge_series,
        config.trend_series,
        config.cash_series,
        config.engine,
        config.research_protocol,
        config.futures_constants,
        config.live_gate,
    ):
        assert path.is_absolute()


def test_research_protocol_path_resolved_and_exists() -> None:
    from src.config import load_runtime_config

    config = load_runtime_config()
    assert config.research_protocol.is_absolute()
    assert config.research_protocol.is_file()
    assert config.hedge_series.is_absolute()
    assert config.hedge_series.is_file()
    assert config.trend_series.is_absolute()
    assert config.trend_series.is_file()
    assert config.cash_series.is_absolute()
    assert config.cash_series.is_file()


def test_futures_and_champion_keys_load(tmp_path: Path) -> None:
    from src.config import ConfigError, load_runtime_config

    config = load_runtime_config()
    assert config.futures_constants.is_absolute()
    assert config.futures_constants.is_file()
    assert config.champion_file.is_absolute()

    source = Path("config/runtime.toml").read_text(encoding="utf-8")
    assert "strategies_root" not in source
    legacy = tmp_path / "runtime.toml"
    legacy.write_text(source + 'strategies_root = "config/research/strategies"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="strategies_root"):
        load_runtime_config(legacy)


def test_unknown_key_fails_closed(tmp_path: Path) -> None:
    from src.config import ConfigError, load_runtime_config

    source = Path("config/runtime.toml").read_text(encoding="utf-8")
    extra = tmp_path / "runtime.toml"
    extra.write_text(source + '\nunknown_key = "nope"\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_runtime_config(extra)


def test_missing_referenced_file_fails_closed_with_key_name(tmp_path: Path) -> None:
    from src.config import ConfigError, load_runtime_config

    source = Path("config/runtime.toml").read_text(encoding="utf-8")
    (tmp_path / "config").mkdir()
    broken = tmp_path / "config" / "runtime.toml"
    repo = Path("config/runtime.toml").resolve().parent.parent
    document = source
    for key, relative in (
        ("data_root", "data"),
        ("default_scope", "config/research/kr_swing_2019_v1.toml"),
        ("logs_root", "logs"),
        ("reference_benchmarks", "config/data/reference_benchmarks.toml"),
        ("hedge_series", "config/data/hedge_series.toml"),
        ("trend_series", "config/data/trend_series.toml"),
        ("cash_series", "config/data/cash_series.toml"),
        ("broker_seal", "config/data/broker_seal.toml"),
        ("engine", "config/backtest/default_engine.toml"),
        ("research_protocol", "config/research/protocol.toml"),
        ("futures_constants", "config/market/futures.toml"),
        ("champion_file", "config/research/champion.toml"),
        ("live_gate", "config/research/live_gate.toml"),
    ):
        document = document.replace(f'{key} = "{relative}"', f'{key} = "{repo / relative}"')
    document = document.replace(
        "config/market/krx_market_rules.toml", "config/market/does_not_exist.toml"
    )
    broken.write_text(document, encoding="utf-8")
    with pytest.raises(ConfigError, match="market_rules"):
        load_runtime_config(broken)


def test_blank_path_and_missing_file_fail_closed(tmp_path: Path) -> None:
    import pytest

    from src.config.runtime import ConfigError, _resolve, load_runtime_config

    with pytest.raises(ConfigError, match="non-empty path string"):
        _resolve(tmp_path, "data_root", "  ")
    with pytest.raises(ConfigError, match="missing"):
        load_runtime_config(tmp_path / "absent.toml")
    broken = tmp_path / "broken.toml"
    broken.write_text("data_root = [\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_runtime_config(broken)


def test_missing_champion_file_loads_but_missing_futures_fails(tmp_path: Path) -> None:
    from src.config import ConfigError, load_runtime_config

    source = Path("config/runtime.toml").read_text(encoding="utf-8")
    (tmp_path / "config").mkdir()
    repo = Path("config/runtime.toml").resolve().parent.parent
    document = source
    for key, relative in (
        ("data_root", "data"),
        ("default_scope", "config/research/kr_swing_2019_v1.toml"),
        ("logs_root", "logs"),
        ("reference_benchmarks", "config/data/reference_benchmarks.toml"),
        ("hedge_series", "config/data/hedge_series.toml"),
        ("trend_series", "config/data/trend_series.toml"),
        ("cash_series", "config/data/cash_series.toml"),
        ("broker_seal", "config/data/broker_seal.toml"),
        ("engine", "config/backtest/default_engine.toml"),
        ("research_protocol", "config/research/protocol.toml"),
        ("futures_constants", "config/market/futures.toml"),
        ("champion_file", "config/research/champion.example.toml"),
        ("live_gate", "config/research/live_gate.toml"),
    ):
        document = document.replace(f'{key} = "{relative}"', f'{key} = "{repo / relative}"')
    (tmp_path / "config" / "market").mkdir(parents=True)
    (tmp_path / "config" / "market" / "krx_market_rules.toml").write_bytes(
        (repo / "config/market/krx_market_rules.toml").read_bytes()
    )
    document = document.replace(
        f'"{repo / "config/market/krx_market_rules.toml"}"',
        f'"{tmp_path / "config/market/krx_market_rules.toml"}"',
    )
    (tmp_path / "config" / "research").mkdir(parents=True)
    (tmp_path / "config" / "research" / "champion.example.toml").write_bytes(
        (repo / "config/market/krx_market_rules.toml").read_bytes()
    )
    document = document.replace(
        f'"{repo / "config/research/champion.example.toml"}"',
        f'"{tmp_path / "config/research/champion.example.toml"}"',
    )
    broken = tmp_path / "config" / "runtime.toml"
    broken.write_text(document, encoding="utf-8")
    config = load_runtime_config(broken)
    assert config.champion_file == tmp_path / "config" / "research" / "champion.example.toml"

    missing_champion = document.replace(
        f'"{tmp_path / "config/research/champion.example.toml"}"', f'"{tmp_path / "absent-champion.toml"}"'
    )
    broken.write_text(missing_champion, encoding="utf-8")
    load_runtime_config(broken)

    champion_directory = document.replace(
        f'"{tmp_path / "config/research/champion.example.toml"}"', f'"{tmp_path / "config/research"}"'
    )
    broken.write_text(champion_directory, encoding="utf-8")
    with pytest.raises(ConfigError, match="champion_file"):
        load_runtime_config(broken)

    missing_futures = document.replace(
        f'"{repo / "config/market/futures.toml"}"', f'"{tmp_path / "absent-futures.toml"}"'
    )
    broken.write_text(missing_futures, encoding="utf-8")
    with pytest.raises(ConfigError, match="futures_constants"):
        load_runtime_config(broken)
