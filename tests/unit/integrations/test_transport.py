"""Shared transport invariants: pacing, ledgering, retry classification."""
from __future__ import annotations

import threading


def _ok_response(status_code: int = 200, payload=None, headers=None):
    from types import SimpleNamespace

    payload = {"ok": True} if payload is None else payload
    return SimpleNamespace(status_code=status_code, json=lambda: payload, headers=headers or {}, content=b"{}")


def _transport(**overrides):
    from src.integrations.transport import HttpTransport, RetryPolicy

    params = {
        "provider": "TEST",
        "base_url": "https://example.invalid",
        "min_interval_seconds": 0.0,
        "retry": RetryPolicy(max_attempts=3, base_backoff_seconds=0.1, max_backoff_seconds=1.0),
        "quota": None,
        "timeout_seconds": 5.0,
    }
    params.update(overrides)
    return HttpTransport(**params)


def test_retry_after_wins_over_backoff() -> None:
    from types import SimpleNamespace

    sleeps: list[float] = []
    calls = {"n": 0}

    def fake_get(*_a, **_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(status_code=429, headers={"Retry-After": "7"}, json=lambda: {})
        return _ok_response()

    transport = _transport(session=SimpleNamespace(get=fake_get), sleep=sleeps.append)

    assert transport.get("ep", {}).status_code == 200
    assert calls["n"] == 2
    assert sleeps != []
    assert max(sleeps) >= 7.0


def test_4xx_is_not_retried() -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderTerminalError

    calls = {"n": 0}

    def fake_get(*_a, **_kw):
        calls["n"] += 1
        return _ok_response(status_code=400)

    transport = _transport(session=SimpleNamespace(get=fake_get), sleep=lambda _s: None)

    with pytest.raises(ProviderTerminalError):
        transport.get("ep", {})
    assert calls["n"] == 1


def test_retryable_exhaustion_records_every_attempt(tmp_path) -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderRetryableError
    from src.integrations.quota import LedgerQuotaGate, ProviderQuotaStateStore

    from datetime import UTC, datetime

    root = tmp_path / "ledger"
    store = ProviderQuotaStateStore(root)
    now = datetime(2026, 9, 25, tzinfo=UTC)
    gate = LedgerQuotaGate(store, provider="TEST", daily_limit=1000)
    gate.bind_now(lambda: now)

    calls = {"n": 0}

    def fake_get(*_a, **_kw):
        calls["n"] += 1
        return SimpleNamespace(status_code=503, headers={}, json=lambda: {})

    transport = _transport(session=SimpleNamespace(get=fake_get), quota=gate, sleep=lambda _s: None)

    with pytest.raises(ProviderRetryableError):
        transport.get("ep", {})
    assert calls["n"] == 3
    assert store.remaining_daily_attempts(provider="TEST", now=now, daily_limit=1000) == 997


def test_quota_blocks_before_sending() -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderQuotaExhaustedError

    class _BlockedGate:
        def acquire(self, *, endpoint: str) -> None:
            raise ProviderQuotaExhaustedError("blocked", provider="TEST", endpoint=endpoint)

        def record_rate_limit(self, *, endpoint: str, retry_after: float | None) -> None:
            pass

    calls = {"n": 0}

    def fake_get(*_a, **_kw):
        calls["n"] += 1
        return _ok_response()

    transport = _transport(session=SimpleNamespace(get=fake_get), quota=_BlockedGate())

    with pytest.raises(ProviderQuotaExhaustedError):
        transport.get("ep", {})
    assert calls["n"] == 0


def test_pacing_across_threads() -> None:
    from types import SimpleNamespace

    clock = {"t": 1000.0}
    lock = threading.Lock()
    stamps: list[float] = []

    def monotonic() -> float:
        with lock:
            return clock["t"]

    def sleep(seconds: float) -> None:
        with lock:
            clock["t"] += seconds

    def fake_get(*_a, **_kw):
        with lock:
            stamps.append(clock["t"])
        return _ok_response()

    transport = _transport(
        session=SimpleNamespace(get=fake_get),
        min_interval_seconds=0.2,
        sleep=sleep,
        monotonic=monotonic,
    )

    def _work() -> None:
        for _ in range(5):
            transport.get("ep", {})

    threads = [threading.Thread(target=_work) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(stamps) == 10
    from itertools import pairwise

    ordered = sorted(stamps)
    for first, second in pairwise(ordered):
        assert second - first >= 0.2 - 1e-9


def test_token_cache_removed() -> None:
    import pytest

    with pytest.raises(ImportError):
        from src.integrations.transport import TokenCache  # noqa: F401


def test_retry_policy_rejects_non_positive_attempts() -> None:
    import pytest

    from src.integrations.transport import RetryPolicy

    with pytest.raises(ValueError, match="max_attempts"):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError, match="max_attempts"):
        RetryPolicy(max_attempts=True)


def test_parse_retry_after_branches() -> None:
    from src.integrations.transport import parse_retry_after

    assert parse_retry_after(None) is None
    assert parse_retry_after("   ") is None
    assert parse_retry_after("3") == 3.0
    assert parse_retry_after("not-a-date-nor-number") is None
    future = "Fri, 01 Jan 2038 00:00:00 GMT"
    assert parse_retry_after(future, now=0.0) > 0.0
    past = "Thu, 01 Jan 1970 00:00:00 GMT"
    assert parse_retry_after(past) == 0.0
    assert parse_retry_after(future, now=9999999999.0) == 0.0


def test_provider_property_and_post() -> None:
    from types import SimpleNamespace

    seen: dict[str, object] = {}

    def fake_post(url, *, params=None, json=None, headers=None, timeout=None):
        seen.update({"url": url, "json": json})
        return _ok_response()

    def fake_get(*_args, **_kwargs):
        raise AssertionError("GET must not be used")

    transport = _transport(session=SimpleNamespace(get=fake_get, post=fake_post), sleep=lambda _s: None)

    assert transport.provider == "TEST"
    response = transport.post("order", {"a": 1})

    assert response.status_code == 200
    assert seen["url"] == "https://example.invalid/order"
    assert seen["json"] == {"a": 1}


def test_form_post_sends_urlencoded_data() -> None:
    from types import SimpleNamespace

    seen: dict[str, object] = {}
    acquires: list[str] = []

    class _Gate:
        def acquire(self, *, endpoint: str) -> None:
            acquires.append(endpoint)

        def record_rate_limit(self, *, endpoint: str, retry_after: float | None) -> None:
            pass

    def fake_post(url, *, params=None, data=None, json=None, headers=None, timeout=None):
        seen.update({"url": url, "data": data, "json": json})
        return _ok_response()

    transport = _transport(
        session=SimpleNamespace(get=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("GET must not be used")), post=fake_post),
        quota=_Gate(), sleep=lambda _s: None,
    )

    response = transport.post_form("disclosure/details.do", {"method": "searchDetailsSub", "pageIndex": "2"})

    assert response.status_code == 200
    assert seen["url"] == "https://example.invalid/disclosure/details.do"
    assert seen["data"] == {"method": "searchDetailsSub", "pageIndex": "2"}
    assert seen["json"] is None
    assert acquires == ["disclosure/details.do"]


def test_429_records_rate_limit_and_retries() -> None:
    from types import SimpleNamespace

    from src.integrations.errors import ProviderRetryableError
    from src.integrations.transport import RetryPolicy

    recorded: list[dict[str, object]] = []

    class _Gate:
        def acquire(self, *, endpoint: str) -> None:
            pass

        def record_rate_limit(self, *, endpoint: str, retry_after: float | None) -> None:
            recorded.append({"endpoint": endpoint, "retry_after": retry_after})

    calls = {"n": 0}

    def fake_get(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            return SimpleNamespace(status_code=429, headers={}, json=lambda: {})
        return _ok_response()

    transport = _transport(session=SimpleNamespace(get=fake_get), quota=_Gate(), sleep=lambda _s: None)

    assert transport.get("ep", {}).status_code == 200
    assert calls["n"] == 3
    assert len(recorded) == 2

    def always_429(*_args, **_kwargs):
        return SimpleNamespace(status_code=429, headers={"Retry-After": "1"}, json=lambda: {})

    transport = _transport(
        session=SimpleNamespace(get=always_429),
        quota=_Gate(),
        sleep=lambda _s: None,
        retry=RetryPolicy(max_attempts=2),
    )
    try:
        transport.get("ep", {})
    except ProviderRetryableError:
        pass
    else:
        raise AssertionError("expected retryable exhaustion")


def test_unlisted_5xx_is_terminal() -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderTerminalError

    calls = {"n": 0}

    def fake_get(*_args, **_kwargs):
        calls["n"] += 1
        return SimpleNamespace(status_code=501, headers={}, json=lambda: {})

    transport = _transport(session=SimpleNamespace(get=fake_get), sleep=lambda _s: None)

    with pytest.raises(ProviderTerminalError, match="501"):
        transport.get("ep", {})
    assert calls["n"] == 1


def test_connection_exhaustion_raises_retryable() -> None:
    import pytest
    from types import SimpleNamespace

    import requests

    from src.integrations.errors import ProviderRetryableError
    from src.integrations.transport import RetryPolicy

    def always_fail(*_args, **_kwargs):
        raise requests.exceptions.ConnectionError("down")

    transport = _transport(
        session=SimpleNamespace(get=always_fail),
        retry=RetryPolicy(max_attempts=2, base_backoff_seconds=0.0, max_backoff_seconds=0.0),
        sleep=lambda _s: None,
    )

    with pytest.raises(ProviderRetryableError, match="transport failed"):
        transport.get("ep", {})


def test_quota_error_from_classify_is_recorded() -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderQuotaExhaustedError

    recorded: list[str] = []

    class _Gate:
        def acquire(self, *, endpoint: str) -> None:
            pass

        def record_rate_limit(self, *, endpoint: str, retry_after: float | None) -> None:
            recorded.append(endpoint)

    def fake_get(*_args, **_kwargs):
        return _ok_response()

    def _classify(_response) -> None:
        raise ProviderQuotaExhaustedError("quota", provider="TEST", endpoint="ep")

    transport = _transport(session=SimpleNamespace(get=fake_get), quota=_Gate(), sleep=lambda _s: None)

    with pytest.raises(ProviderQuotaExhaustedError):
        transport.get("ep", {}, classify=_classify)
    assert recorded == ["ep"]


def _host_pacer(state_path, *, interval=0.1, clock=None, sleeps=None):  # type: ignore[no-untyped-def]
    from src.integrations.transport import HostPacer

    params: dict = {"min_interval_seconds": interval}
    if clock is not None:
        params["clock"] = clock
    if sleeps is not None:
        params["sleep"] = sleeps.append
    else:
        params["sleep"] = lambda _s: None
    return HostPacer(state_path, **params)


def test_host_pacer_spaces_attempts_across_holders(tmp_path) -> None:
    import json

    import pytest

    state = tmp_path / "quota" / "dart_host_pacer.json"
    state.parent.mkdir(parents=True)
    clock = {"t": 1000.0}
    sleeps: list[float] = []
    first = _host_pacer(state, clock=lambda: clock["t"], sleeps=sleeps)
    second = _host_pacer(state, clock=lambda: clock["t"], sleeps=sleeps)

    slots: list[float] = []
    for turn in range(5):
        (first if turn % 2 == 0 else second).wait_turn()
        slots.append(json.loads(state.read_text(encoding="utf-8"))["next_allowed"] - 0.1)

    assert len(slots) == 5
    assert len(set(slots)) == 5
    assert slots == sorted(slots)
    from itertools import pairwise

    for before, after in pairwise(slots):
        assert after - before >= 0.1 - 1e-9
    for slot, slept in zip(slots[1:], sleeps, strict=True):
        assert slept == pytest.approx(slot - 1000.0)


def test_host_pacer_recovers_corrupt_state_file(tmp_path) -> None:
    import json

    state = tmp_path / "quota" / "dart_host_pacer.json"
    state.parent.mkdir(parents=True)
    state.write_text("garbage{{{", encoding="utf-8")
    _host_pacer(state, clock=lambda: 500.0).wait_turn()
    assert json.loads(state.read_text(encoding="utf-8"))["next_allowed"] == 500.1

    state.write_text(json.dumps({"next_allowed": "soon"}), encoding="utf-8")
    _host_pacer(state, clock=lambda: 500.0).wait_turn()
    assert json.loads(state.read_text(encoding="utf-8"))["next_allowed"] == 500.1


def test_transport_without_pacer_is_unchanged() -> None:
    from types import SimpleNamespace

    clock = {"t": 2000.0}
    sleeps: list[float] = []
    calls = {"n": 0}

    def fake_get(*_a, **_kw):
        calls["n"] += 1
        return _ok_response()

    transport = _transport(
        session=SimpleNamespace(get=fake_get),
        min_interval_seconds=1.0,
        sleep=sleeps.append,
        monotonic=lambda: clock["t"],
        host_pacer=None,
    )

    assert transport.get("ep", {}).status_code == 200
    assert transport.get("ep", {}).status_code == 200
    assert calls["n"] == 2
    assert sleeps == [1.0]


def test_retries_also_wait_for_the_host_slot(tmp_path) -> None:
    from types import SimpleNamespace

    state = tmp_path / "quota" / "dart_host_pacer.json"
    state.parent.mkdir(parents=True)
    turns = {"n": 0}
    inner = _host_pacer(state, clock=lambda: 300.0)
    real_wait = inner.wait_turn

    def _counted() -> None:
        turns["n"] += 1
        real_wait()

    inner.wait_turn = _counted  # type: ignore[method-assign]
    calls = {"n": 0}

    def fake_get(*_a, **_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(status_code=503, headers={}, json=lambda: {})
        return _ok_response()

    transport = _transport(session=SimpleNamespace(get=fake_get), sleep=lambda _s: None, host_pacer=inner)

    assert transport.get("ep", {}).status_code == 200
    assert calls["n"] == 2
    assert turns["n"] == 2


def test_host_pacer_rejects_non_positive_interval(tmp_path) -> None:
    import pytest

    from src.integrations.transport import HostPacer

    with pytest.raises(ValueError, match="min_interval_seconds"):
        HostPacer(tmp_path / "pacer.json", min_interval_seconds=0)
    with pytest.raises(ValueError, match="min_interval_seconds"):
        HostPacer(tmp_path / "pacer.json", min_interval_seconds=-0.5)


def test_error_classify_retries_vendor_throttle_on_403() -> None:
    from types import SimpleNamespace

    from src.integrations.errors import ProviderRetryableError

    calls = {"n": 0}

    def fake_post(*_a, **_k):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(status_code=403, headers={}, json=lambda: {})
        return _ok_response()

    def _hook(_response) -> None:
        raise ProviderRetryableError("throttled", provider="TEST", endpoint="ep")

    transport = _transport(session=SimpleNamespace(post=fake_post), sleep=lambda _s: None)

    assert transport.post("ep", {}, error_classify=_hook).status_code == 200
    assert calls["n"] == 2


def test_error_classify_pass_through_keeps_4xx_terminal() -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderTerminalError

    calls = {"n": 0}

    def fake_post(*_a, **_k):
        calls["n"] += 1
        return SimpleNamespace(status_code=403, headers={}, json=lambda: {})

    transport = _transport(session=SimpleNamespace(post=fake_post), sleep=lambda _s: None)

    with pytest.raises(ProviderTerminalError):
        transport.post("ep", {}, error_classify=lambda _r: None)
    assert calls["n"] == 1


def test_error_classify_absent_preserves_existing_behavior() -> None:
    from types import SimpleNamespace

    calls = {"n": 0}

    def fake_post(*_a, **_k):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(status_code=500, headers={}, json=lambda: {})
        return _ok_response()

    transport = _transport(session=SimpleNamespace(post=fake_post), sleep=lambda _s: None)

    assert transport.post("ep", {}).status_code == 200
    assert calls["n"] == 2


def test_error_classify_exhausts_attempts() -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderRetryableError
    from src.integrations.transport import RetryPolicy

    calls = {"n": 0}

    def fake_post(*_a, **_k):
        calls["n"] += 1
        return SimpleNamespace(status_code=403, headers={}, json=lambda: {})

    def _hook(_response) -> None:
        raise ProviderRetryableError("throttled", provider="TEST", endpoint="ep")

    transport = _transport(
        session=SimpleNamespace(post=fake_post),
        sleep=lambda _s: None,
        retry=RetryPolicy(max_attempts=3),
    )

    with pytest.raises(ProviderRetryableError):
        transport.post("ep", {}, error_classify=_hook)
    assert calls["n"] == 3


def test_error_classify_terminal_propagates_unchanged() -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderTerminalError

    calls = {"n": 0}

    def fake_post(*_a, **_k):
        calls["n"] += 1
        return SimpleNamespace(status_code=403, headers={}, json=lambda: {})

    def _hook(_response) -> None:
        raise ProviderTerminalError("denied", provider="TEST", endpoint="ep")

    transport = _transport(session=SimpleNamespace(post=fake_post), sleep=lambda _s: None)

    with pytest.raises(ProviderTerminalError, match="denied"):
        transport.post("ep", {}, error_classify=_hook)
    assert calls["n"] == 1


def test_error_classify_quota_propagates_unchanged() -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderQuotaExhaustedError

    calls = {"n": 0}

    def fake_post(*_a, **_k):
        calls["n"] += 1
        return SimpleNamespace(status_code=500, headers={}, json=lambda: {})

    def _hook(_response) -> None:
        raise ProviderQuotaExhaustedError("quota", provider="TEST", endpoint="ep")

    transport = _transport(session=SimpleNamespace(post=fake_post), sleep=lambda _s: None)

    with pytest.raises(ProviderQuotaExhaustedError):
        transport.post("ep", {}, error_classify=_hook)
    assert calls["n"] == 1


def test_retry_logs_one_warning_per_retry(caplog) -> None:  # type: ignore[no-untyped-def]
    import logging
    from types import SimpleNamespace

    calls = {"n": 0}

    def fake_get(*_a, **_kw):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(status_code=503, headers={}, json=lambda: {})
        return _ok_response()

    caplog.set_level(logging.INFO, logger="src.integrations.transport")
    transport = _transport(session=SimpleNamespace(get=fake_get), sleep=lambda _s: None)
    assert transport.get("ep", {}).status_code == 200
    retries = [r.getMessage() for r in caplog.records if "stage=http_retry" in r.getMessage()]
    assert len(retries) == 1
    assert "attempt=1/" in retries[0]
    assert retries[0].endswith("cause=http_503")
    assert not [r for r in caplog.records if "stage=http_failed" in r.getMessage()]


def test_exhausted_retries_log_error(caplog) -> None:  # type: ignore[no-untyped-def]
    import logging
    from types import SimpleNamespace

    import pytest
    import requests

    from src.integrations.errors import ProviderRetryableError

    def fake_get(*_a, **_kw):  # type: ignore[no-untyped-def]
        raise requests.exceptions.ConnectionError("https://example.invalid/ep?key=1")

    caplog.set_level(logging.INFO, logger="src.integrations.transport")
    transport = _transport(session=SimpleNamespace(get=fake_get), sleep=lambda _s: None)
    with pytest.raises(ProviderRetryableError):
        transport.get("ep", {"key": "1"})
    retries = [r for r in caplog.records if "stage=http_retry" in r.getMessage()]
    failed = [r for r in caplog.records if "stage=http_failed" in r.getMessage()]
    assert len(retries) == 2
    assert len(failed) == 1
    assert failed[0].levelno == logging.ERROR
    assert failed[0].getMessage() == (
        "[SYS] stage=http_failed provider=TEST endpoint=ep attempts=3 cause=ConnectionError"
    )
    assert "key=1" not in caplog.text
    assert "example.invalid" not in caplog.text


def test_no_logging_on_success_or_terminal_4xx(caplog) -> None:  # type: ignore[no-untyped-def]
    import logging
    from types import SimpleNamespace

    import pytest

    from src.integrations.errors import ProviderTerminalError

    caplog.set_level(logging.INFO, logger="src.integrations.transport")
    ok = _transport(session=SimpleNamespace(get=lambda *_a, **_kw: _ok_response()), sleep=lambda _s: None)
    ok.get("ep", {})
    not_found = _transport(
        session=SimpleNamespace(get=lambda *_a, **_kw: _ok_response(status_code=404)), sleep=lambda _s: None
    )
    with pytest.raises(ProviderTerminalError):
        not_found.get("ep", {})
    assert not [r for r in caplog.records if "stage=http_" in r.getMessage()]



def test_morning_budget_caps_timeout_and_refuses_retry_after() -> None:
    from types import SimpleNamespace

    import pytest

    from src.integrations.errors import ProviderRetryableError

    options = []

    def get(*args, **kwargs):
        options.append(kwargs)
        return _ok_response(status_code=503, headers={"Retry-After": "60"})

    transport = _transport(
        session=SimpleNamespace(get=get), remaining_seconds=lambda: 2.0, sleep=lambda _: pytest.fail("retry sleep"),
    )
    with pytest.raises(ProviderRetryableError, match="HTTP 503"):
        transport.get("ep", {})
    assert len(options) == 1
    assert options[0]["timeout"] == (1.0, 1.0)
    assert options[0]["allow_redirects"] is False


def test_morning_budget_refuses_send_and_preserves_timeout() -> None:
    from types import SimpleNamespace

    import pytest
    from requests.exceptions import ReadTimeout

    from src.integrations.errors import ProviderRetryableError

    def get(*args, **kwargs):
        raise ReadTimeout

    quota = SimpleNamespace(acquire=lambda **_: pytest.fail("quota attempt"))
    transport = _transport(session=SimpleNamespace(get=get), remaining_seconds=lambda: 0.0, quota=quota)
    with pytest.raises(ProviderRetryableError, match="budget exhausted"):
        transport.get("ep", {})
    transport = _transport(
        session=SimpleNamespace(get=get), remaining_seconds=lambda: 0.05, sleep=lambda _: pytest.fail("retry sleep"),
    )
    with pytest.raises(ProviderRetryableError) as failed:
        transport.get("ep", {})
    assert isinstance(failed.value.__cause__, ReadTimeout)


def test_morning_budget_expires_during_quota_or_pacing() -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderRetryableError

    remaining = 2.0
    attempts = 0

    def acquire(**kwargs):
        nonlocal attempts, remaining
        attempts += 1
        if attempts == 2:
            remaining = 0.25

    transport = _transport(
        session=SimpleNamespace(get=lambda *args, **kwargs: _ok_response()),
        remaining_seconds=lambda: remaining, quota=SimpleNamespace(acquire=acquire),
        min_interval_seconds=1.0, monotonic=lambda: 0.0,
    )
    assert transport.get("ep", {}).status_code == 200
    with pytest.raises(ProviderRetryableError, match="before pacing"):
        transport.get("ep", {})


def test_previous_failure_survives_budget_loss_before_retry() -> None:
    import pytest
    from types import SimpleNamespace
    from requests.exceptions import ReadTimeout

    from src.integrations.errors import ProviderRetryableError

    def get(*args, **kwargs):
        raise ReadTimeout

    for available in ([10.0, 10.0, 10.0, 0.0], [10.0, 10.0, 10.0, 0.5, 0.5]):
        budget = iter(available)
        transport = _transport(
            session=SimpleNamespace(get=get), remaining_seconds=lambda budget=budget: next(budget), sleep=lambda _: None,
            monotonic=lambda: 0.0, min_interval_seconds=1.0,
        )
        with pytest.raises(ProviderRetryableError) as failed:
            transport.get("ep", {})
        assert isinstance(failed.value.__cause__, ReadTimeout)


def test_budget_refuses_retry_requested_by_classification() -> None:
    import pytest
    from types import SimpleNamespace

    from src.integrations.errors import ProviderRetryableError

    def classify(_):
        raise ProviderRetryableError("provider response not ready")

    transport = _transport(
        session=SimpleNamespace(get=lambda *args, **kwargs: _ok_response()),
        remaining_seconds=lambda: 0.05, sleep=lambda _: pytest.fail("retry sleep"),
    )
    with pytest.raises(ProviderRetryableError, match="provider response not ready"):
        transport.get("ep", {}, classify=classify)
