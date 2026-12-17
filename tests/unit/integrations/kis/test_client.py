"""KIS business-error and storage-free collector invariants."""


def test_business_error_is_terminal(tmp_path) -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderTerminalError
    from src.integrations.kis.client import KisClient, KisCredentials

    calls = {"n": 0}

    def fake_get(*_args, **_kwargs):
        calls["n"] += 1
        return SimpleNamespace(
            status_code=200,
            headers={},
            json=lambda: {"rt_cd": "1", "msg_cd": "999999", "msg1": "non-retryable business rejection"},
        )

    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
    )
    client.ensure_token = lambda: "token"  # type: ignore[method-assign]
    client.session = SimpleNamespace(get=fake_get, post=lambda *a, **k: None)  # type: ignore[assignment]
    client._sync_session()

    with pytest.raises(ProviderTerminalError):
        client.inquire_price("005930")
    assert calls["n"] == 1


def test_collectors_do_not_write_storage(tmp_path) -> None:
    from datetime import date

    from src.integrations.kis.investor_flow import KisInvestorFlowCollector

    class _FakeClient:
        def inquire_investor_trade_by_stock_daily(self, symbol, anchor):
            return (
                {
                    "stck_bsop_date": anchor.strftime("%Y%m%d"),
                    "frgn_shnu_tr_pbmn": "1",
                    "frgn_seln_tr_pbmn": "0",
                    "frgn_ntby_tr_pbmn": "1",
                    "orgn_ntby_tr_pbmn": "0",
                    "prsn_ntby_tr_pbmn": "-1",
                },
            )

    root = tmp_path / "workspace"
    response = KisInvestorFlowCollector(client=_FakeClient()).fetch("005930", date(2024, 1, 2))

    assert len(response.rows) == 1
    assert list(root.rglob("*")) == []


def _policy(**overrides):
    from src.config.providers import KisPolicy

    params = {
        "app_key_env": "KIS_APP_KEY",
        "app_secret_env": "KIS_APP_SECRET",
        "account_no_env": "KIS_ACCOUNT_NO",
        "account_product_code_env": "KIS_ACCOUNT_PRODUCT_CODE",
        "env_env": "KIS_ENV",
        "circuit_threshold": 3,
        "daily_limit": 20000,
        "investor_flow_rows_per_page": 30,
        "min_interval_seconds": 0.001,
        "max_attempts": 3,
    }
    params.update(overrides)
    return KisPolicy(**params)


def test_credentials_from_env_variants(monkeypatch) -> None:
    import pytest

    from src.integrations.kis.client import KisCredentials

    monkeypatch.setenv("KIS_APP_KEY", "k")
    monkeypatch.setenv("KIS_APP_SECRET", "s")
    monkeypatch.setenv("KIS_ACCOUNT_NO", "87654321")
    monkeypatch.setenv("KIS_ACCOUNT_PRODUCT_CODE", "02")
    monkeypatch.setenv("KIS_ENV", "real")

    creds = KisCredentials.from_env(_policy(), env="demo")

    assert creds.env == "demo"
    assert (creds.account_no, creds.account_product_code) == ("87654321", "02")

    monkeypatch.setenv("KIS_ACCOUNT_NO", "12345678")
    monkeypatch.setenv("KIS_ACCOUNT_PRODUCT_CODE", "")

    with pytest.raises(ValueError, match="account number"):
        KisCredentials.from_env(_policy())


def test_default_policy_fallback_when_config_missing(monkeypatch, tmp_path) -> None:
    import src.integrations.kis.client as kis_client
    from src.integrations.kis.client import KisClient, KisCredentials

    monkeypatch.setattr(kis_client, "load_runtime_config", lambda: (_ for _ in ()).throw(RuntimeError("no cfg")))

    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
    )

    assert client._retryable_codes == ()


def test_min_interval_explicit_and_policy_pace(tmp_path) -> None:
    from src.integrations.kis.client import KisClient, KisCredentials

    creds = KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo")
    assert KisClient(creds, token_cache_dir=tmp_path, min_interval_seconds=0.5)._transport._min_interval == 0.5
    assert KisClient(creds, token_cache_dir=tmp_path, policy=_policy(min_interval_seconds=2.0))._transport._min_interval == 2.0


def test_token_roundtrip_rejects_insecure_and_corrupt(tmp_path) -> None:
    from datetime import datetime, timedelta

    from src.integrations.kis.client import KisClient, KisCredentials

    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(),
    )
    assert client._token_cache_path.parent == tmp_path

    client._access_token = None
    client._load_cached_token()
    assert client._access_token is None

    expire_at = datetime.now() + timedelta(hours=1)
    client._save_cached_token("tok", expire_at)
    assert (client._token_cache_path.stat().st_mode & 0o777) == 0o600
    client._access_token = None
    client._token_expire_at = None
    client._load_cached_token()
    assert client._access_token == "tok"

    client._token_cache_path.write_text("not json", encoding="utf-8")
    client._token_cache_path.chmod(0o600)
    client._access_token = None
    client._load_cached_token()
    assert client._access_token is None

    client._token_cache_path.write_text("{}", encoding="utf-8")
    client._token_cache_path.chmod(0o600)
    client._load_cached_token()
    assert client._access_token is None

    client._save_cached_token("tok", datetime.now() - timedelta(hours=1))
    client._access_token = None
    client._load_cached_token()
    assert client._access_token is None

    client._token_cache_path.write_text("{}", encoding="utf-8")
    client._token_cache_path.chmod(0o644)
    client._access_token = None
    client._load_cached_token()
    assert client._access_token is None


def test_request_new_token_paths(tmp_path) -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderTerminalError
    from src.integrations.kis.client import KisClient, KisCredentials

    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(),
    )

    client.session = SimpleNamespace(
        post=lambda *a, **k: SimpleNamespace(
            status_code=200, raise_for_status=lambda: None, json=lambda: {"access_token": "t", "expires_in": 3600}
        )
    )  # type: ignore[assignment]
    assert client._request_new_token() == "t"
    assert client.ensure_token() == "t"

    client.session = SimpleNamespace(
        post=lambda *a, **k: SimpleNamespace(
            status_code=200, raise_for_status=lambda: None, json=lambda: {"expires_in": 3600}
        )
    )  # type: ignore[assignment]
    client._access_token = None
    client._token_expire_at = None
    with pytest.raises(ProviderTerminalError, match="token"):
        client._request_new_token()


def test_call_retries_retryable_business_code(tmp_path) -> None:
    from types import SimpleNamespace

    from src.integrations.kis.client import KisClient, KisCredentials

    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(retryable_msg_codes=("900",)),
    )
    client.ensure_token = lambda: "token"  # type: ignore[method-assign]
    calls = {"n": 0}

    def fake_get(*_a, **_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(status_code=200, headers={}, json=lambda: {"rt_cd": "1", "msg_cd": "900", "msg1": "900 try later"})
        return SimpleNamespace(status_code=200, headers={}, json=lambda: {"rt_cd": "0", "output": {"a": 1}})

    client.session = SimpleNamespace(get=fake_get, post=lambda *a, **k: None)  # type: ignore[assignment]
    client._sync_session()

    assert client.inquire_price("005930") == {"a": 1}
    assert calls["n"] == 2


def test_call_rejects_invalid_json_and_non_object(tmp_path) -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderRetryableError, ProviderTerminalError
    from src.integrations.kis.client import KisClient, KisCredentials

    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(),
    )
    client.ensure_token = lambda: "token"  # type: ignore[method-assign]

    def bad_json():
        raise ValueError("no json")

    client.session = SimpleNamespace(get=lambda *_a, **_k: SimpleNamespace(status_code=200, headers={}, json=bad_json), post=lambda *a, **k: None)  # type: ignore[assignment]
    client._sync_session()
    with pytest.raises(ProviderRetryableError, match="invalid JSON"):
        client.inquire_price("005930")

    client.session = SimpleNamespace(get=lambda *_a, **_k: SimpleNamespace(status_code=200, headers={}, json=lambda: ["x"]), post=lambda *a, **k: None)  # type: ignore[assignment]
    client._sync_session()
    with pytest.raises(ProviderTerminalError, match="must be an object"):
        client.inquire_price("005930")


def test_place_order_sends_single_post_without_hashkey(tmp_path) -> None:
    from types import SimpleNamespace

    from src.integrations.kis.client import KisClient, KisCredentials

    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(),
    )
    client.ensure_token = lambda: "token"  # type: ignore[method-assign]
    posts: list[tuple[str, dict]] = []

    def fake_post(url, *_a, **kw):
        posts.append((str(url), dict(kw.get("headers") or {})))
        return SimpleNamespace(status_code=200, headers={}, json=lambda: {"rt_cd": "0", "output": {"ODNO": "1"}})

    client.session = SimpleNamespace(get=lambda *_a, **_k: None, post=fake_post)  # type: ignore[assignment]
    client._sync_session()

    client.place_order("005930", "buy", 1, market=_MARKET, session=_SESSION, rules=_RULES)

    assert len(posts) == 1
    url, headers = posts[0]
    assert url.endswith("/uapi/domestic-stock/v1/trading/order-cash")
    assert "hashkey" not in {k.lower() for k in headers}
    assert headers["tr_id"] == "VTTC0012U"


def test_malformed_outputs_and_balance_and_psbl(tmp_path) -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderTerminalError
    from src.integrations.kis.client import KisClient, KisCredentials

    def _client(payload):
        client = KisClient(
            KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
            token_cache_dir=tmp_path,
            policy=_policy(),
        )
        client.ensure_token = lambda: "token"  # type: ignore[method-assign]
        client.session = SimpleNamespace(get=lambda *_a, **_k: SimpleNamespace(status_code=200, headers={}, json=lambda: dict(payload)), post=lambda *a, **k: None)  # type: ignore[assignment]
        client._sync_session()
        return client

    with pytest.raises(ProviderTerminalError, match="inquire_price"):
        _client({"output": ["x"]}).inquire_price("005930")
    with pytest.raises(ProviderTerminalError, match="output2 must be a list"):
        _client({"output2": {}}).inquire_investor_trade_by_stock_daily("005930", __import__("datetime").date(2024, 1, 2))
    with pytest.raises(ProviderTerminalError, match="output1 malformed"):
        _client({"output1": {}, "output2": []}).inquire_balance()
    with pytest.raises(ProviderTerminalError, match="output2 malformed"):
        _client({"output1": [], "output2": {}}).inquire_balance()
    with pytest.raises(ProviderTerminalError, match="inquire_psbl_order"):
        _client({"output": []}).inquire_psbl_order("005930")


def test_limit_order_math_and_post(tmp_path) -> None:
    from datetime import date
    from pathlib import Path

    from src.core.market_rules import KrxMarket, load_krx_market_rules
    from src.integrations.kis.client import KisClient, KisCredentials

    rules = load_krx_market_rules(Path("config/market/krx_market_rules.toml"))
    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(),
    )
    bodies: list[dict] = []

    def fake_call(*, method, path, tr_id=None, params=None, body=None, include_auth=True):
        bodies.append(dict(body or {}))
        return {"rt_cd": "0", "output": {}}

    client._call = fake_call  # type: ignore[method-assign]
    client.place_order(symbol="005930", side="buy", qty=1, price=4993.0, order_type="limit",
                       market=KrxMarket.KOSPI, session=date(2024, 1, 2), rules=rules)

    assert bodies[0]["ORD_UNPR"] == "4990"


def test_numeric_extractors_skip_unparseable(tmp_path) -> None:
    from src.integrations.kis.client import KisClient

    assert KisClient.extract_cash({"dnca_tot_amt": "xx", "nxdy_excc_amt": "5"}) == 5.0
    assert KisClient.extract_total_equity({"tot_evlu_amt": "xx"}) == 0.0
    assert KisClient.extract_current_price({"stck_prpr": "xx", "cur_prc": "7"}) == 7.0

from pathlib import Path


def _order_rules():
    from datetime import date

    from src.core.market_rules import KrxMarket, load_krx_market_rules

    rules = load_krx_market_rules(Path("config/market/krx_market_rules.toml"))
    return KrxMarket.KOSPI, date(2024, 1, 2), rules


_MARKET, _SESSION, _RULES = _order_rules()


def test_kis_client_rejects_invalid_order_without_network(tmp_path: Path) -> None:
    import pytest

    from src.integrations.kis.client import KisClient, KisCredentials

    credentials = KisCredentials(
        app_key='key',
        app_secret='secret',
        account_no='12345678',
        account_product_code='01',
        env='demo',
    )
    client = KisClient(credentials, token_cache_dir=tmp_path)

    with pytest.raises(ValueError, match='qty'):
        client.place_order(
            symbol='005930', side='buy', qty=0,
            market=_MARKET, session=_SESSION, rules=_RULES,
        )


def test_kis_token_cache_rejects_insecure_file(tmp_path) -> None:
    from datetime import datetime, timedelta

    from src.integrations.kis.client import KisClient, KisCredentials

    client = KisClient(KisCredentials('key', 'secret', '12345678', '01', env='demo'))
    client._token_cache_path = tmp_path / 'token.json'
    client._token_cache_path.write_text(
        '{"access_token": "cached", "expire_at": "'
        + (datetime.now() + timedelta(hours=1)).isoformat()
        + '"}',
        encoding='utf-8',
    )
    client._token_cache_path.chmod(0o644)

    client._load_cached_token()

    assert client._access_token is None


def _search_client(monkeypatch=None, response=None):
    from src.integrations.kis.client import KisClient, KisCredentials

    client = KisClient(KisCredentials('key', 'secret', '12345678', '01', env='demo'))
    calls: list[dict] = []
    payload = {'output': response} if response is not None else {'output': {'std_idst_clsf_cd': '032604'}}

    def fake_call(*, method, path, tr_id=None, params=None, body=None, include_auth=True):
        calls.append({'method': method, 'path': path, 'tr_id': tr_id, 'params': dict(params or {})})
        return dict(payload)

    client._call = fake_call  # type: ignore[method-assign]
    return client, calls


def test_search_stock_info_sends_documented_request() -> None:
    raw = {'std_idst_clsf_cd': '032604', 'std_idst_clsf_cd_name': '통신 및 방송 장비 제조업'}
    client, calls = _search_client(response=raw)

    assert client.search_stock_info('005930') == raw
    assert len(calls) == 1
    assert calls[0]['method'] == 'GET'
    assert calls[0]['path'] == '/uapi/domestic-stock/v1/quotations/search-stock-info'
    assert calls[0]['tr_id'] == 'CTPF1002R'
    assert calls[0]['params'] == {'PRDT_TYPE_CD': '300', 'PDNO': '005930'}


def test_search_stock_info_rejects_blank_symbol() -> None:
    import pytest

    client, calls = _search_client(response={})
    with pytest.raises(ValueError, match='symbol is required'):
        client.search_stock_info('   ')
    assert calls == []


def test_search_stock_info_rejects_malformed_output() -> None:
    import pytest

    client, _ = _search_client(response=['not-a-dict'])
    with pytest.raises(RuntimeError, match='search-stock-info'):
        client.search_stock_info('005930')


def test_every_http_attempt_is_paced(tmp_path) -> None:
    from types import SimpleNamespace

    from src.integrations.kis.client import KisClient, KisCredentials

    class _CountingLimiter:
        def __init__(self) -> None:
            self.calls = 0

        def acquire(self) -> float:
            self.calls += 1
            return 0.0

    limiter = _CountingLimiter()
    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(max_attempts=3, retryable_msg_codes=("900",)),
        limiter=limiter,
    )
    client.ensure_token = lambda: "token"  # type: ignore[method-assign]
    calls = {"n": 0}

    def fake_get(*_a, **_kw):
        calls["n"] += 1
        if calls["n"] < 3:
            return SimpleNamespace(status_code=200, headers={}, json=lambda: {"rt_cd": "1", "msg_cd": "900", "msg1": "900 later"})
        return SimpleNamespace(status_code=200, headers={}, json=lambda: {"rt_cd": "0", "output": {"a": 1}})

    client.session = SimpleNamespace(get=fake_get, post=lambda *a, **k: None)  # type: ignore[assignment]
    client._sync_session()
    client._transport._sleep = lambda _s: None

    assert client.inquire_price("005930") == {"a": 1}
    assert calls["n"] == 3
    assert limiter.calls == 3


def test_rejected_token_triggers_one_refresh_and_one_retry(tmp_path) -> None:
    from types import SimpleNamespace

    from src.integrations.kis.client import KisClient, KisCredentials

    seen_tokens: list[str] = []
    ensure_calls: list[dict] = []

    class _Store:
        def ensure(self, issue, *, rejected=None):
            ensure_calls.append({"rejected": rejected})
            if rejected is None:
                return "T1"
            assert rejected == "T1"
            return "T2"

    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(),
        token_store=_Store(),
    )
    calls = {"n": 0}

    def fake_get(*_a, **_kw):
        headers = _kw.get("headers", {})
        seen_tokens.append(headers.get("authorization", ""))
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(status_code=200, headers={}, json=lambda: {"rt_cd": "1", "msg_cd": "EGW00121", "msg1": "expired"})
        return SimpleNamespace(status_code=200, headers={}, json=lambda: {"rt_cd": "0", "output": {"a": 2}})

    client.session = SimpleNamespace(get=fake_get, post=lambda *a, **k: None)  # type: ignore[assignment]
    client._sync_session()

    assert client.inquire_price("005930") == {"a": 2}
    assert calls["n"] == 2
    assert [c["rejected"] for c in ensure_calls] == [None, "T1"]
    assert seen_tokens == ["Bearer T1", "Bearer T2"]


def test_rate_limit_code_is_retried_then_surfaced(tmp_path) -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderRetryableError
    from src.integrations.kis.client import KisClient, KisCredentials

    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(max_attempts=3),
    )
    client.ensure_token = lambda: "token"  # type: ignore[method-assign]
    calls = {"n": 0}

    def fake_get(*_a, **_kw):
        calls["n"] += 1
        return SimpleNamespace(status_code=200, headers={}, json=lambda: {"rt_cd": "1", "msg_cd": "EGW00201", "msg1": "limit"})

    client.session = SimpleNamespace(get=fake_get, post=lambda *a, **k: None)  # type: ignore[assignment]
    client._sync_session()
    client._transport._sleep = lambda _s: None

    with pytest.raises(ProviderRetryableError):
        client.inquire_price("005930")
    assert calls["n"] == 3


def test_pool_slot_credentials(monkeypatch, tmp_path) -> None:
    import pytest

    from src.config import ConfigError
    from src.integrations.kis.client import KisCredentials

    monkeypatch.setenv("KIS_DATA_5_APP_KEY", "pool-key")
    monkeypatch.setenv("KIS_DATA_5_APP_SECRET", "pool-secret")
    creds = KisCredentials.from_pool_slot(5)
    assert (creds.app_key, creds.app_secret) == ("pool-key", "pool-secret")

    monkeypatch.delenv("KIS_DATA_9_APP_KEY", raising=False)
    monkeypatch.delenv("KIS_DATA_9_APP_SECRET", raising=False)
    with pytest.raises(ConfigError) as exc_info:
        KisCredentials.from_pool_slot(9)
    assert "KIS_DATA_9_APP_KEY" in str(exc_info.value)
    assert "pool-key" not in str(exc_info.value)


def test_asking_price_exp_ccn_sends_documented_request(tmp_path) -> None:
    from src.integrations.kis.client import KisClient, KisCredentials

    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(),
    )
    calls: list[dict] = []

    def fake_call(*, method, path, tr_id=None, params=None, body=None, include_auth=True):
        calls.append({"method": method, "path": path, "tr_id": tr_id, "params": dict(params or {})})
        return {"rt_cd": "0", "output": {}}

    client._call = fake_call  # type: ignore[method-assign]
    out = client.inquire_asking_price_exp_ccn("005930")
    assert out == {"rt_cd": "0", "output": {}}
    assert calls[0]["path"] == "/uapi/domestic-stock/v1/quotations/inquire-asking-price-exp-ccn"
    assert calls[0]["tr_id"] == "FHKST01010200"
    assert calls[0]["params"] == {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": "005930"}


def test_pool_token_issue_paces_and_skips_legacy_cache(tmp_path) -> None:
    from types import SimpleNamespace

    from src.integrations.kis.admission import SharedTokenStore
    from src.integrations.kis.client import KisClient, KisCredentials

    class _CountingLimiter:
        def __init__(self) -> None:
            self.calls = 0

        def acquire(self) -> float:
            self.calls += 1
            return 0.0

    limiter = _CountingLimiter()
    store = SharedTokenStore(tmp_path / "pool", "pool-key")
    client = KisClient(
        KisCredentials(app_key="pool-key", app_secret="s", account_no="", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(),
        limiter=limiter,
        token_store=store,
    )
    client.session = SimpleNamespace(
        post=lambda *a, **k: SimpleNamespace(
            status_code=200, raise_for_status=lambda: None, json=lambda: {"access_token": "P1", "expires_in": 86400}
        )
    )  # type: ignore[assignment]

    assert client.ensure_token() == "P1"
    assert limiter.calls == 1
    assert list(tmp_path.glob("kis_token_*.json")) == []

    client._load_cached_token()
    client._save_cached_token("x", __import__("datetime").datetime.now())
    assert list(tmp_path.glob("kis_token_*.json")) == []
    assert client.ensure_token() == "P1"
    assert limiter.calls == 1


def test_legacy_token_request_is_paced(tmp_path) -> None:
    from types import SimpleNamespace

    from src.integrations.kis.client import KisClient, KisCredentials

    class _CountingLimiter:
        def __init__(self) -> None:
            self.calls = 0

        def acquire(self) -> float:
            self.calls += 1
            return 0.0

    limiter = _CountingLimiter()
    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(),
        limiter=limiter,
    )
    client.session = SimpleNamespace(
        post=lambda *a, **k: SimpleNamespace(
            status_code=200, raise_for_status=lambda: None, json=lambda: {"access_token": "L1", "expires_in": 3600}
        )
    )  # type: ignore[assignment]
    assert client._request_new_token() == "L1"
    assert limiter.calls == 1


def test_rejected_token_twice_is_terminal_after_one_retry(tmp_path) -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderTerminalError
    from src.integrations.kis.client import KisClient, KisCredentials

    ensure_calls: list[str | None] = []

    class _Store:
        def ensure(self, issue, *, rejected=None):
            ensure_calls.append(rejected)
            return "T1" if rejected is None else "T2"

    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(),
        token_store=_Store(),
    )
    calls = {"n": 0}

    def fake_get(*_a, **_kw):
        calls["n"] += 1
        return SimpleNamespace(status_code=200, headers={}, json=lambda: {"rt_cd": "1", "msg_cd": "EGW00123", "msg1": "expired"})

    client.session = SimpleNamespace(get=fake_get, post=lambda *a, **k: None)  # type: ignore[assignment]
    client._sync_session()

    with pytest.raises(ProviderTerminalError):
        client.inquire_price("005930")
    assert calls["n"] == 2
    assert ensure_calls == [None, "T1"]


def test_token_issue_without_access_token_is_terminal(tmp_path) -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderTerminalError
    from src.integrations.kis.admission import SharedTokenStore
    from src.integrations.kis.client import KisClient, KisCredentials

    client = KisClient(
        KisCredentials(app_key="pool-key", app_secret="s", account_no="", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(),
        token_store=SharedTokenStore(tmp_path / "pool", "pool-key"),
    )
    client.session = SimpleNamespace(
        post=lambda *a, **k: SimpleNamespace(
            status_code=200, raise_for_status=lambda: None, json=lambda: {"error_code": "EGW00133"}
        )
    )  # type: ignore[assignment]

    with pytest.raises(ProviderTerminalError, match="Failed to issue token"):
        client.ensure_token()
    assert list((tmp_path / "pool").glob("token_*.json")) == []


def test_asking_price_exp_ccn_requires_symbol(tmp_path) -> None:
    import pytest

    from src.integrations.kis.client import KisClient, KisCredentials

    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(),
    )
    with pytest.raises(ValueError, match="symbol is required"):
        client.inquire_asking_price_exp_ccn("  ")


def test_build_pool_client_binds_shared_limiter_and_store(monkeypatch, tmp_path) -> None:
    import pytest

    from src.integrations.kis import build_pool_client
    from src.integrations.kis.admission import AdmissionClass, AdmissionDirNotSharedError, kis_key_id

    monkeypatch.setenv("KIS_DATA_5_APP_KEY", "pool-key")
    monkeypatch.setenv("KIS_DATA_5_APP_SECRET", "pool-secret")
    monkeypatch.setenv("KIS_TOKEN_CACHE_DIR", str(tmp_path))
    key_id = kis_key_id("pool-key")

    client = build_pool_client(_policy(pool_slot=5))
    assert client.creds.app_key == "pool-key"
    assert client._limiter._state_path == tmp_path / f"tps_{key_id}.state"
    assert client._limiter._max_lead == 0.25
    assert client._token_store._token_path == tmp_path / f"token_{key_id}.json"

    critical = build_pool_client(_policy(pool_slot=5), admission_class=AdmissionClass.CRITICAL)
    assert critical._limiter._max_lead is None

    with pytest.raises(AdmissionDirNotSharedError):
        build_pool_client(_policy(pool_slot=5, require_shared_admission=True))


def test_default_client_follows_loaded_policy(monkeypatch, tmp_path) -> None:
    from types import SimpleNamespace

    import src.integrations.kis as kis

    monkeypatch.setenv("KIS_DATA_5_APP_KEY", "pool-key")
    monkeypatch.setenv("KIS_DATA_5_APP_SECRET", "pool-secret")
    monkeypatch.setenv("KIS_TOKEN_CACHE_DIR", str(tmp_path / "pool"))
    monkeypatch.setenv("KIS_APP_KEY", "primary-key")
    monkeypatch.setenv("KIS_APP_SECRET", "primary-secret")
    monkeypatch.setenv("KIS_ACCOUNT_NO", "12345678-01")
    monkeypatch.delenv("KIS_ACCOUNT_PRODUCT_CODE", raising=False)
    monkeypatch.setenv("KIS_ENV", "demo")
    monkeypatch.setattr(kis, "load_runtime_config", lambda: SimpleNamespace(logs_root=tmp_path))
    monkeypatch.setattr("src.integrations.kis.client.load_runtime_config", lambda: SimpleNamespace(logs_root=tmp_path))

    monkeypatch.setattr(kis, "load_provider_policy", lambda _cfg: SimpleNamespace(kis=_policy(pool_slot=5)))
    pooled = kis.default_client()
    assert pooled.creds.app_key == "pool-key"
    assert pooled._token_store is not None

    monkeypatch.setattr(kis, "load_provider_policy", lambda _cfg: SimpleNamespace(kis=_policy()))
    primary = kis.default_client()
    assert primary.creds.app_key == "primary-key"
    assert primary._limiter is None
    assert primary._token_store is None


def test_post_token_http_error_logs_status_and_error_code_and_reraises(tmp_path, caplog) -> None:  # type: ignore[no-untyped-def]
    import logging
    from types import SimpleNamespace

    import pytest
    import requests

    from src.integrations.kis.client import KisClient, KisCredentials

    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(),
    )

    def _forbidden() -> None:
        raise requests.HTTPError("403 Forbidden")

    client.session = SimpleNamespace(  # type: ignore[assignment]
        post=lambda *a, **k: SimpleNamespace(
            status_code=403, raise_for_status=_forbidden, json=lambda: {"error_code": "EGW00103"}
        )
    )
    caplog.set_level(logging.WARNING, logger="src.integrations.kis.client")
    with pytest.raises(requests.HTTPError):
        client._post_token()
    warnings = [r.getMessage() for r in caplog.records if "stage=kis_token" in r.getMessage()]
    assert warnings == ["[SYS] stage=kis_token status=failed http=403 error_code=EGW00103"]


def test_post_token_missing_access_token_does_not_echo_payload(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from types import SimpleNamespace

    import pytest

    from src.integrations.errors import ProviderTerminalError
    from src.integrations.kis.client import KisClient, KisCredentials

    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(),
    )
    client.session = SimpleNamespace(  # type: ignore[assignment]
        post=lambda *a, **k: SimpleNamespace(
            status_code=200, raise_for_status=lambda: None, json=lambda: {"foo": "s3cret"}
        )
    )
    with pytest.raises(ProviderTerminalError) as excinfo:
        client._post_token()
    assert "s3cret" not in str(excinfo.value)
    assert "error_code=-" in str(excinfo.value)


def test_post_token_error_code_absent_for_non_json_or_non_object_body(tmp_path, caplog) -> None:  # type: ignore[no-untyped-def]
    import logging
    from types import SimpleNamespace

    import pytest
    import requests

    from src.integrations.kis.client import KisClient, KisCredentials

    client = KisClient(
        KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo"),
        token_cache_dir=tmp_path,
        policy=_policy(),
    )

    def _failing() -> None:
        raise requests.HTTPError("500")

    def _not_json() -> object:
        raise ValueError("not json")

    caplog.set_level(logging.WARNING, logger="src.integrations.kis.client")
    for body in (_not_json, lambda: ["oops"]):
        client.session = SimpleNamespace(  # type: ignore[assignment]
            post=lambda *a, _body=body, **k: SimpleNamespace(status_code=500, raise_for_status=_failing, json=_body)
        )
        with pytest.raises(requests.HTTPError):
            client._post_token()
    assert [r.getMessage() for r in caplog.records if "stage=kis_token" in r.getMessage()] == [
        "[SYS] stage=kis_token status=failed http=500 error_code=-",
        "[SYS] stage=kis_token status=failed http=500 error_code=-",
    ]



def test_session_full_reply_is_retryable_only_when_configured(tmp_path) -> None:
    import pytest

    from src.config.providers import load_provider_policy
    from src.config.runtime import load_runtime_config
    from src.integrations.errors import ProviderRetryableError, ProviderTerminalError
    from src.integrations.kis.client import KisClient, KisCredentials

    reply = {"rt_cd": "9", "msg1": "SESSION FULL"}
    creds = KisCredentials(app_key="k", app_secret="s", account_no="1", account_product_code="01", env="demo")

    retrying = KisClient(creds, token_cache_dir=tmp_path, policy=_policy(retryable_msg_codes=("SESSION FULL",)))
    with pytest.raises(ProviderRetryableError):
        retrying._classify_business(reply, endpoint="inquire-price")

    terminal = KisClient(creds, token_cache_dir=tmp_path, policy=_policy())
    with pytest.raises(ProviderTerminalError):
        terminal._classify_business(reply, endpoint="inquire-price")

    assert "SESSION FULL" in load_provider_policy(load_runtime_config()).kis.retryable_msg_codes
