"""Provider policy invariants: moved values are unchanged and unsafe values fail closed."""
from __future__ import annotations

import pytest


def _policy():  # type: ignore[no-untyped-def]
    from src.config import load_provider_policy, load_runtime_config

    return load_provider_policy(load_runtime_config())


def test_moved_values_are_unchanged() -> None:
    provider = _policy()

    primary = provider.dart_key("OPENDART_API_KEY")
    assert (primary.daily_limit, primary.daily_budget, primary.daily_reserve) == (20000, 16000, 400)
    assert (primary.min_interval_seconds, primary.max_workers) == (0.2, 2)

    assert provider.dart.circuit_threshold == 3
    assert provider.dart.requests_per_identity == 3
    assert provider.dart.batch_identities == 500
    assert [tuple(window) for window in provider.dart.shared_ip_avoid_windows_kst] == [("21:25", "21:50")]

    assert provider.primary_key_env == "OPENDART_API_KEY"
    assert provider.default_key_env == "OPENDART_API_KEY"
    assert provider.dart_key(provider.default_key_env).default is True
    assert provider.dart_key(provider.primary_key_env).default is True
    assert tuple(provider.dart.disclosure_types) == ("A", "I001", "I002", "I003")
    assert (provider.kis.app_key_env, provider.kis.app_secret_env) == ("KIS_APP_KEY", "KIS_APP_SECRET")
    assert provider.kis.min_interval_seconds == 1.0
    assert provider.kis.max_attempts == 3
    assert provider.kis.circuit_threshold == 3
    assert provider.kis.daily_limit == 20000
    assert provider.kis.investor_flow_rows_per_page == 30
    assert provider.krx.circuit_threshold == 3
    assert provider.krx.daily_limit == 10000
    assert provider.kind.circuit_threshold == 3
    assert provider.kind.min_interval_seconds == 1.0
    assert provider.kind.daily_limit == 5000
    assert tuple(provider.kind.search_keywords) == ("상장폐지", "정리매매", "관리종목")
    assert tuple(provider.kind.document_titles) == ("상장폐지", "관리종목지정", "관리종목지정해제")
    assert provider.ls.circuit_threshold == 3
    assert provider.ls.max_sessions_per_request == 700
    assert provider.ls.daily_limit == 10000


def test_earnings_release_policy_loads_from_toml() -> None:
    provider = _policy()

    assert provider.earnings_releases.max_filing_lag_days == 135
    filters = {item.code: item.parameter for item in provider.dart.disclosure_filters}
    assert filters["I002"] == "pblntf_detail_ty"


def test_earnings_release_policy_rejects_non_positive_lag() -> None:
    import pydantic
    import pytest

    from src.config.providers import EarningsReleasePolicy

    with pytest.raises(pydantic.ValidationError, match="positive"):
        EarningsReleasePolicy(max_filing_lag_days=0)
    with pytest.raises(pydantic.ValidationError):
        EarningsReleasePolicy(max_filing_lag_days=-5)


def test_undeclared_key_is_rejected() -> None:
    from src.config import ConfigError

    with pytest.raises(ConfigError):
        _policy().dart_key("OPENDART_API_KEY_9")


def test_single_key_declared_as_default() -> None:
    provider = _policy()

    assert set(provider.dart.keys) == {"OPENDART_API_KEY"}
    assert provider.dart_key("OPENDART_API_KEY").default is True
    assert provider.default_key_env == "OPENDART_API_KEY"
    assert provider.primary_key_env == provider.default_key_env
    assert provider.dart.host_min_interval_seconds == 0.1


def test_multi_key_policy_still_supported() -> None:
    from src.config.providers import DartKeyPolicy
    from tests.fixtures.dart_keys import SECOND_KEY_ENV, with_second_dart_key

    provider = with_second_dart_key(_policy())
    primary = provider.dart_key("OPENDART_API_KEY")
    second = provider.dart_key(SECOND_KEY_ENV)

    assert isinstance(second, DartKeyPolicy)
    assert provider.default_key_env == "OPENDART_API_KEY"
    assert second.default is False
    assert provider.runner("dart", key_env="OPENDART_API_KEY").daily_budget == primary.daily_budget
    assert provider.runner("dart", key_env=SECOND_KEY_ENV).daily_budget == second.daily_budget == 19500


def test_provision_env_lists_only_primary_dart_key() -> None:
    import tomllib
    from pathlib import Path

    repo = Path(__file__).resolve().parents[3]
    secrets = tomllib.loads((repo / "config" / "data" / "provision_env.toml").read_text(encoding="utf-8"))[
        "secret_keys"
    ]

    assert "OPENDART_API_KEY" in secrets
    assert not [name for name in secrets if name.startswith("OPENDART_API_KEY_")]


def test_host_interval_floor_enforced() -> None:
    import pydantic

    from src.config.providers import DartPolicy

    provider = _policy()
    with pytest.raises(pydantic.ValidationError):
        DartPolicy(**{**_dart_kwargs(provider), "host_min_interval_seconds": 0.01})
    with pytest.raises(pydantic.ValidationError):
        DartPolicy(**{**_dart_kwargs(provider), "host_min_interval_seconds": 0.0})


def test_unsafe_interval_is_rejected() -> None:
    import pydantic

    from src.config.providers import DartKeyPolicy

    with pytest.raises(pydantic.ValidationError):
        DartKeyPolicy(
            daily_limit=20000,
            daily_budget=1000,
            daily_reserve=10,
            min_interval_seconds=0.01,
            max_workers=4,
        )


def test_key_budget_and_reserve_are_validated() -> None:
    import pydantic

    from src.config.providers import DartKeyPolicy

    with pytest.raises(pydantic.ValidationError, match="must be below"):
        DartKeyPolicy(
            daily_limit=20000,
            daily_budget=20000,
            daily_reserve=10,
            min_interval_seconds=0.1,
            max_workers=4,
        )
    with pytest.raises(pydantic.ValidationError, match="daily_reserve"):
        DartKeyPolicy(
            daily_limit=20000,
            daily_budget=1000,
            daily_reserve=1000,
            min_interval_seconds=0.1,
            max_workers=4,
        )


def test_default_key_falls_back_to_primary_without_marker() -> None:
    import pydantic

    import pytest

    from src.config import load_provider_policy, load_runtime_config
    from src.config.providers import DartPolicy
    from tests.fixtures.dart_keys import with_second_dart_key

    provider = with_second_dart_key(load_provider_policy(load_runtime_config()))
    assert provider.default_key_env == provider.primary_key_env
    unmarked = provider.model_copy(
        update={
            "dart": provider.dart.model_copy(
                update={
                    "keys": {
                        key_env: policy.model_copy(update={"default": False})
                        for key_env, policy in provider.dart.keys.items()
                    }
                }
            )
        }
    )
    assert unmarked.default_key_env == unmarked.primary_key_env

    with pytest.raises(pydantic.ValidationError, match="disclosure_types"):
        DartPolicy(
            circuit_threshold=3,
            requests_per_identity=3,
            batch_identities=500,
            host_min_interval_seconds=0.1,
            shared_ip_avoid_windows_kst=[],
            disclosure_types=["  "],
            keys=dict(provider.dart.keys),
        )


def _dart_kwargs(provider):  # type: ignore[no-untyped-def]
    return {
        "circuit_threshold": 3,
        "requests_per_identity": 3,
        "batch_identities": 500,
        "host_min_interval_seconds": provider.dart.host_min_interval_seconds,
        "shared_ip_avoid_windows_kst": [],
        "keys": dict(provider.dart.keys),
    }


def test_disclosure_type_code_maps_to_pblntf_ty() -> None:
    from src.config.providers import DartPolicy

    provider = _policy()
    policy = DartPolicy(**{**_dart_kwargs(provider), "disclosure_types": ["A"]})

    (single,) = policy.disclosure_filters

    assert (single.code, single.parameter) == ("A", "pblntf_ty")


def test_disclosure_detail_code_maps_to_pblntf_detail_ty() -> None:
    from src.config.providers import DartPolicy

    provider = _policy()
    policy = DartPolicy(**{**_dart_kwargs(provider), "disclosure_types": ["I001"]})

    (single,) = policy.disclosure_filters

    assert (single.code, single.parameter) == ("I001", "pblntf_detail_ty")


def test_malformed_disclosure_code_rejected() -> None:
    import pytest

    from src.config import ConfigError, load_provider_policy, load_runtime_config
    from src.config.providers import DartPolicy
    from src.config.runtime import RuntimeConfig

    provider = _policy()
    import pydantic

    for bad in ("A1", "a"):
        with pytest.raises((ConfigError, pydantic.ValidationError)):
            DartPolicy(**{**_dart_kwargs(provider), "disclosure_types": [bad]})

    runtime = load_runtime_config()

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        (tmp_root / "config").mkdir()
        lines = ["[dart]", "disclosure_types = ['A1']", "circuit_threshold = 3",
                 "requests_per_identity = 3", "batch_identities = 500"]
        (tmp_root / "config" / "providers.toml").write_text("\n".join(lines), encoding="utf-8")
        with pytest.raises(ConfigError):
            load_provider_policy(RuntimeConfig(**{**runtime.model_dump(), "repo_root": tmp_root}))


def test_corp_codes_max_age_defaults_to_30_days() -> None:
    assert _policy().dart.corp_codes_max_age_days == 30


def test_dividend_plausibility_policy_values() -> None:
    policy = _policy().dividends

    assert (
        policy.max_yield,
        policy.max_yield_ratio,
        policy.min_paid_share_fraction,
        policy.correction_window_days,
    ) == (0.5, 2.0, 0.5, 45)


def test_dividend_plausibility_policy_rejects_bad_values() -> None:
    import pydantic
    import pytest

    from src.config.providers import DividendPlausibilityPolicy

    with pytest.raises(pydantic.ValidationError):
        DividendPlausibilityPolicy(max_yield=0.0)
    with pytest.raises(pydantic.ValidationError):
        DividendPlausibilityPolicy(max_yield_ratio=-0.1)
    with pytest.raises(pydantic.ValidationError):
        DividendPlausibilityPolicy(min_paid_share_fraction=0.0)
    with pytest.raises(pydantic.ValidationError):
        DividendPlausibilityPolicy(correction_window_days=-1)


def test_disclosure_filter_helper_rejects_malformed_code() -> None:
    import pytest

    from src.config import ConfigError
    from src.config.providers import disclosure_filter_for_code

    with pytest.raises(ConfigError):
        disclosure_filter_for_code("A1")


def test_invalid_provider_policy_fails_closed() -> None:
    import pydantic

    import pytest

    from src.config import load_provider_policy, load_runtime_config
    from src.config.providers import DartPolicy, KisPolicy

    provider = load_provider_policy(load_runtime_config())
    with pytest.raises(pydantic.ValidationError, match="at least one key"):
        DartPolicy(**{**_dart_kwargs(provider), "keys": {}})
    with pytest.raises(pydantic.ValidationError, match="HH:MM"):
        DartPolicy(**{**_dart_kwargs(provider), "shared_ip_avoid_windows_kst": [["9:00", "10:00"]]})
    with pytest.raises(pydantic.ValidationError, match="non-empty"):
        KisPolicy(
            app_key_env="  ",
            app_secret_env="S",
            account_no_env="A",
            account_product_code_env="P",
            env_env="E",
            circuit_threshold=3,
            daily_limit=20000,
            investor_flow_rows_per_page=30,
            min_interval_seconds=1.0,
            max_attempts=3,
        )


def test_missing_or_invalid_provider_file_fails_closed(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import pytest

    from src.config import ConfigError, load_provider_policy, load_runtime_config
    from src.config.runtime import RuntimeConfig

    runtime = load_runtime_config()
    empty_root = tmp_path / "empty-repo"
    empty_root.mkdir()
    with pytest.raises(ConfigError, match="missing"):
        load_provider_policy(RuntimeConfig(**{**runtime.model_dump(), "repo_root": empty_root}))

    bad_toml_root = tmp_path / "bad-toml-repo"
    config_dir = bad_toml_root / "config"
    config_dir.mkdir(parents=True)
    (config_dir / "providers.toml").write_text("{broken", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_provider_policy(RuntimeConfig(**{**runtime.model_dump(), "repo_root": bad_toml_root}))

    bad_values_root = tmp_path / "bad-values-repo"
    bad_config_dir = bad_values_root / "config"
    bad_config_dir.mkdir(parents=True)
    (bad_config_dir / "providers.toml").write_text("[dart]\ncircuit_threshold = 0\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid"):
        load_provider_policy(RuntimeConfig(**{**runtime.model_dump(), "repo_root": bad_values_root}))


def test_secrets_are_never_echoed(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.config import ConfigError, read_secret

    monkeypatch.delenv("OPENDART_API_KEY_MISSING_FOR_TEST", raising=False)
    with pytest.raises(ConfigError) as exc_info:
        read_secret("OPENDART_API_KEY_MISSING_FOR_TEST")

    assert str(exc_info.value) == "secret OPENDART_API_KEY_MISSING_FOR_TEST is not set (source ~/.quant_env.sh)"

    monkeypatch.setenv("OPENDART_API_KEY_MISSING_FOR_TEST", "s3cr3t-value")
    assert read_secret("OPENDART_API_KEY_MISSING_FOR_TEST") == "s3cr3t-value"


def test_blank_env_names_are_rejected() -> None:
    import pytest

    from src.config.providers import KrxPolicy, LsPolicy

    with pytest.raises(ValueError, match="KRX env names must be non-empty"):
        KrxPolicy(api_key_env="  ", circuit_threshold=3, min_interval_seconds=1.5, daily_limit=10000)
    with pytest.raises(ValueError, match="LS env names must be non-empty"):
        LsPolicy(
            app_key_env="L1",
            app_secret_env="",
            circuit_threshold=3,
            max_sessions_per_request=700,
            broker_dir_env="KIS_TOKEN_CACHE_DIR",
            token_lock_timeout_seconds=30.0,
            token_expiry_margin_seconds=180.0,
            daily_limit=10000,
            quote_final_time_kst="18:10",
            close_snapshot_start_kst="15:45",
            close_snapshot_end_kst="15:59",
            quote_batch=50,
        )


def test_runner_policy_per_provider() -> None:
    from src.config import ConfigError
    from tests.fixtures.dart_keys import with_second_dart_key

    provider = _policy()

    dart = provider.runner("dart")
    assert (dart.quota_provider, dart.daily_budget, dart.daily_reserve) == ("DART", 16000, 400)
    assert dart.circuit_threshold == 3
    assert tuple(dart.avoid_windows_kst) == (("21:25", "21:50"),)
    with_second = with_second_dart_key(provider).runner("dart", key_env="OPENDART_API_KEY_2")
    assert (with_second.daily_budget, with_second.daily_reserve) == (19500, 500)

    ls = provider.runner("ls")
    assert (ls.quota_provider, ls.daily_budget, ls.daily_reserve) == ("LS", 10000, 0)
    assert ls.circuit_threshold == 3
    assert ls.avoid_windows_kst == ()

    krx = provider.runner("krx")
    assert (krx.quota_provider, krx.daily_budget, krx.daily_reserve) == ("KRX", 10000, 0)
    assert krx.circuit_threshold == 3
    assert krx.avoid_windows_kst == ()

    kis = provider.runner("kis")
    assert (kis.quota_provider, kis.daily_budget, kis.daily_reserve) == ("KIS", 20000, 0)
    assert kis.circuit_threshold == 3
    assert kis.avoid_windows_kst == ()

    kind = provider.runner("kind")
    assert (kind.quota_provider, kind.daily_budget, kind.daily_reserve) == ("KIND", 5000, 0)
    assert kind.circuit_threshold == 3
    assert kind.avoid_windows_kst == ()

    with pytest.raises(ConfigError, match="unknown provider"):
        provider.runner("nyse")
    with pytest.raises(ConfigError, match="no declared policy"):
        provider.runner("dart", key_env="OPENDART_API_KEY_9")


def test_kind_policy_rejects_empty_keyword_list() -> None:
    import pydantic
    import pytest

    from src.config.providers import KindPolicy

    with pytest.raises(pydantic.ValidationError):
        KindPolicy(
            circuit_threshold=3,
            min_interval_seconds=1.0,
            daily_limit=5000,
            search_keywords=[],
            document_titles=["상장폐지"],
            max_stale_sessions=5,
        )
    with pytest.raises(pydantic.ValidationError):
        KindPolicy(
            circuit_threshold=3,
            min_interval_seconds=1.0,
            daily_limit=5000,
            search_keywords=["상장폐지", "  "],
            document_titles=["상장폐지"],
            max_stale_sessions=5,
        )


def test_document_parser_defaults_to_untrusted_gate() -> None:
    """Fail closed: a policy that does not say so never trusts document facts.

    The shipped file flips ``trusted`` only after the precision benchmark passes,
    so the default is checked on the model and the gate values on the shipped file.
    """
    from src.config.providers import DocumentParserPolicy

    assert DocumentParserPolicy().trusted is False
    provider = _policy()
    assert provider.dart.document_parser.min_precision == 0.995
    assert provider.dart.document_parser.benchmark_sample == 300


def test_document_parser_rejects_bad_precision() -> None:
    import pydantic
    import pytest

    from src.config.providers import DocumentParserPolicy

    with pytest.raises(pydantic.ValidationError):
        DocumentParserPolicy(trusted=False, min_precision=0.0, benchmark_sample=300)
    with pytest.raises(pydantic.ValidationError):
        DocumentParserPolicy(trusted=False, min_precision=1.5, benchmark_sample=300)


def test_document_parser_rejects_bad_sample() -> None:
    import pydantic
    import pytest

    from src.config.providers import DocumentParserPolicy

    with pytest.raises(pydantic.ValidationError):
        DocumentParserPolicy(trusted=False, min_precision=0.995, benchmark_sample=0)


def test_kind_policy_loads_max_stale_sessions() -> None:
    assert _policy().kind.max_stale_sessions == 5


def test_kind_policy_accepts_zero_budget() -> None:
    from src.config.providers import KindPolicy

    values = _policy().kind.model_dump()
    values["max_stale_sessions"] = 0
    assert KindPolicy.model_validate(values).max_stale_sessions == 0


def test_kind_policy_rejects_negative_budget() -> None:
    import pydantic
    import pytest

    from src.config.providers import KindPolicy

    with pytest.raises(pydantic.ValidationError):
        KindPolicy(
            circuit_threshold=3,
            min_interval_seconds=1.0,
            daily_limit=5000,
            search_keywords=["상장폐지"],
            document_titles=["상장폐지"],
            max_stale_sessions=-1,
        )


def test_kind_policy_requires_budget() -> None:
    import pydantic
    import pytest

    from src.config.providers import KindPolicy

    with pytest.raises(pydantic.ValidationError):
        KindPolicy(
            circuit_threshold=3,
            min_interval_seconds=1.0,
            daily_limit=5000,
            search_keywords=["상장폐지"],
            document_titles=["상장폐지"],
        )


def test_kind_policy_relay_fields_default_and_load() -> None:
    provider = _policy()

    assert (
        provider.kind.relay_window_lookback_days,
        provider.kind.relay_document_lookback_days,
        provider.kind.relay_max_age_hours,
        provider.kind.relay_clock_skew_seconds,
        provider.kind.relay_attempts,
    ) == (14, 14, 36, 300, 3)


def test_kind_policy_relay_fields_reject_non_positive() -> None:
    import pydantic
    import pytest

    from src.config.providers import KindPolicy

    values = _policy().kind.model_dump()
    values["relay_max_age_hours"] = 0
    with pytest.raises(pydantic.ValidationError):
        KindPolicy.model_validate(values)


def test_kis_pool_admission_policy_loads() -> None:
    import pydantic
    import pytest

    from src.config.providers import KisPolicy

    provider = _policy()
    assert provider.kis.pool_slot == 5
    assert provider.kis.admission_class == "bulk"
    assert provider.kis.admission_dir_env == "KIS_TOKEN_CACHE_DIR"
    assert provider.kis.require_shared_admission is False

    with pytest.raises(pydantic.ValidationError):
        KisPolicy(
            app_key_env="K",
            app_secret_env="S",
            account_no_env="A",
            account_product_code_env="P",
            env_env="E",
            circuit_threshold=3,
            daily_limit=20000,
            investor_flow_rows_per_page=30,
            min_interval_seconds=1.0,
            max_attempts=3,
            pool_slot=5,
            admission_class="ultra",  # type: ignore[arg-type]
        )


def test_dbsec_policy_loads_from_repo_toml() -> None:
    provider = _policy()

    assert provider.dbsec.app_key_env == "DB_APP_KEY"
    assert provider.runner("dbsec").quota_provider == "DBSEC"


def test_dbsec_policy_rejects_removed_rate_keys() -> None:
    import pydantic
    import pytest

    from src.config.providers import DbsecPolicy

    values = _policy().dbsec.model_dump()
    values["app_min_interval_seconds"] = 0.05
    with pytest.raises(pydantic.ValidationError):
        DbsecPolicy.model_validate(values)


def test_dbsec_policy_rejects_overlapping_code_classes() -> None:
    import pydantic
    import pytest

    from src.config.providers import DbsecPolicy

    values = _policy().dbsec.model_dump()
    values["retryable_rsp_codes"] = (*values["retryable_rsp_codes"], "IGW00121")
    with pytest.raises(pydantic.ValidationError):
        DbsecPolicy.model_validate(values)


def test_dbsec_policy_rejects_blank_env_name() -> None:
    import pydantic
    import pytest

    from src.config.providers import DbsecPolicy

    values = _policy().dbsec.model_dump()
    values["app_key_env"] = "   "
    with pytest.raises(pydantic.ValidationError):
        DbsecPolicy.model_validate(values)


def test_dbsec_policy_loads_collection_schedule_from_repo_toml() -> None:
    provider = _policy()

    assert provider.dbsec.session_final_time_kst == "20:10"
    assert provider.dbsec.lookback_sessions == 5
    assert provider.dbsec.closing_bar_count == 400
    assert provider.dbsec.chunk_units == 50
    assert tuple(provider.dbsec.equity_market_names) == ("거래소", "코스닥")
    assert provider.dbsec.master_valid_until_kst == "08:00"


def test_dbsec_policy_rejects_invalid_final_time() -> None:
    import pydantic
    import pytest

    from src.config.providers import DbsecPolicy

    values = _policy().dbsec.model_dump()
    values["session_final_time_kst"] = "25:00"
    with pytest.raises(pydantic.ValidationError):
        DbsecPolicy.model_validate(values)


def test_dbsec_policy_rejects_closing_bar_count_over_vendor_cap() -> None:
    import pydantic
    import pytest

    from src.config.providers import DbsecPolicy

    values = _policy().dbsec.model_dump()
    values["closing_bar_count"] = 2001
    with pytest.raises(pydantic.ValidationError):
        DbsecPolicy.model_validate(values)


def test_dbsec_policy_rejects_blank_equity_market_names() -> None:
    import pydantic
    import pytest

    from src.config.providers import DbsecPolicy

    values = _policy().dbsec.model_dump()
    values["equity_market_names"] = ["거래소", "  "]
    with pytest.raises(pydantic.ValidationError):
        DbsecPolicy.model_validate(values)


def test_dbsec_reconcile_policy_loads_from_toml() -> None:
    policy = _policy().dbsec

    assert (
        policy.reconcile_min_match_rate,
        policy.reconcile_min_coverage,
        policy.reconcile_ready_sessions,
        policy.reconcile_sample_limit,
    ) == (0.999, 0.995, 20, 20)


def test_dbsec_policy_contract_fields() -> None:
    provider = _policy()

    assert provider.dbsec.broker_dir_env == "KIS_TOKEN_CACHE_DIR"
    assert provider.dbsec.legacy_token_dir_env == "DBSEC_TOKEN_CACHE_DIR"
    assert provider.dbsec.token_expiry_margin_seconds == 720.0
    assert provider.ls.broker_dir_env == "KIS_TOKEN_CACHE_DIR"
    assert provider.ls.token_expiry_margin_seconds == 180.0


def test_ls_policy_rejects_local_min_interval() -> None:
    import pydantic
    import pytest

    from src.config.providers import LsPolicy

    values = _policy().ls.model_dump()
    values["min_interval_seconds"] = 1.05
    with pytest.raises(pydantic.ValidationError):
        LsPolicy.model_validate(values)


def test_ls_quote_policy_loads_from_repo_toml() -> None:
    provider = _policy()

    assert provider.ls.quote_final_time_kst == "18:10"
    assert (provider.ls.close_snapshot_start_kst, provider.ls.close_snapshot_end_kst) == ("15:45", "15:59")
    assert provider.ls.quote_batch == 50


def test_ls_policy_rejects_bad_quote_time_and_batch_over_cap() -> None:
    import pydantic
    import pytest

    from src.config.providers import LsPolicy

    for field, bad in (
        ("quote_final_time_kst", "25:00"),
        ("quote_final_time_kst", "1810"),
        ("quote_batch", 51),
        ("close_snapshot_start_kst", "15:60"),
        ("close_snapshot_end_kst", "15:4"),
        ("close_snapshot_end_kst", "15:40"),
    ):
        values = _policy().ls.model_dump()
        values[field] = bad
        with pytest.raises(pydantic.ValidationError):
            LsPolicy.model_validate(values)


def test_broker_env_names_non_blank() -> None:
    import pydantic
    import pytest

    from src.config.providers import DbsecPolicy, LsPolicy

    dbsec = _policy().dbsec.model_dump()
    dbsec["broker_dir_env"] = " "
    with pytest.raises(pydantic.ValidationError):
        DbsecPolicy.model_validate(dbsec)

    ls = _policy().ls.model_dump()
    ls["broker_dir_env"] = " "
    with pytest.raises(pydantic.ValidationError):
        LsPolicy.model_validate(ls)


def test_dbsec_reconcile_policy_rejects_out_of_range_rates() -> None:
    import pydantic
    import pytest

    from src.config.providers import DbsecPolicy

    for field, bad in (
        ("reconcile_min_match_rate", 0.0),
        ("reconcile_min_match_rate", 1.5),
        ("reconcile_min_coverage", 0.0),
        ("reconcile_min_coverage", 2.0),
    ):
        values = _policy().dbsec.model_dump()
        values[field] = bad
        with pytest.raises(pydantic.ValidationError):
            DbsecPolicy.model_validate(values)


def test_kis_master_policy_loads_from_toml() -> None:
    from src.config.providers import KisMasterPolicy

    provider = _policy()

    assert provider.kis_master == KisMasterPolicy(
        base_url="https://new.real.download.dws.co.kr/common/master",
        files={"kospi": "kospi_code.mst.zip", "kosdaq": "kosdaq_code.mst.zip"},
        circuit_threshold=3,
        min_interval_seconds=1.0,
        timeout_seconds=30.0,
        daily_limit=40,
        max_bytes=8_000_000,
        min_recapture_minutes=120,
    )
    runner = provider.runner("kis_master")
    assert runner.quota_provider == "KISMASTER"
    assert runner.daily_budget == 40


@pytest.mark.parametrize(
    "overrides",
    [
        {"files": {"kospi": "kospi_code.mst.zip"}},
        {"files": {"kospi": "kospi_code.mst.zip", "kosdaq": "kosdaq_code.zip"}},
        {"base_url": "http://new.real.download.dws.co.kr/common/master"},
    ],
)
def test_kis_master_policy_rejects_bad_files(overrides: dict) -> None:
    from pydantic import ValidationError

    from src.config.providers import KisMasterPolicy

    values = {
        "base_url": "https://new.real.download.dws.co.kr/common/master",
        "files": {"kospi": "kospi_code.mst.zip", "kosdaq": "kosdaq_code.mst.zip"},
        "circuit_threshold": 3,
        "min_interval_seconds": 1.0,
        "timeout_seconds": 30.0,
        "daily_limit": 40,
        "max_bytes": 8_000_000,
        "min_recapture_minutes": 120,
    }
    values.update(overrides)

    with pytest.raises(ValidationError):
        KisMasterPolicy(**values)
