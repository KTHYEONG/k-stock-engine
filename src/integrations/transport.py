"""Paced, ledgered, retrying HTTP for one provider credential."""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Protocol, TypedDict

import requests

from src.integrations.errors import (
    ProviderQuotaExhaustedError,
    ProviderRetryableError,
    ProviderTerminalError,
)

_DEFAULT_RETRY_STATUSES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_LOG = logging.getLogger(__name__)

ClassifyHook = Callable[[requests.Response], None]


class _RedirectOptions(TypedDict, total=False):
    allow_redirects: bool


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Bounded exponential backoff policy."""

    max_attempts: int
    base_backoff_seconds: float = 0.5
    max_backoff_seconds: float = 5.0
    retry_statuses: frozenset[int] = field(default_factory=lambda: _DEFAULT_RETRY_STATUSES)

    def __post_init__(self) -> None:
        if isinstance(self.max_attempts, bool) or int(self.max_attempts) < 1:
            raise ValueError("max_attempts must be >= 1")


class QuotaGate(Protocol):
    """Pre-flight quota check consulted before every attempt."""

    def acquire(self, *, endpoint: str) -> None:
        """Record one attempt or raise ``ProviderQuotaExhaustedError`` without sending."""
        ...

    def record_rate_limit(self, *, endpoint: str, retry_after: float | None) -> None:
        """Note a 429/quota signal so the ledger blocks the endpoint."""
        ...


class HostSlotGate(Protocol):
    """Cross-process admission hook awaited before every HTTP attempt."""

    def wait_turn(self) -> None: ...


class HostPacer:
    """Cross-process minimum spacing between attempts that share one host-level rate limit.

    Why: in-process pacing cannot see sibling processes; the next-allowed wall-clock instant is kept in a
    lock-protected state file so every process sharing ``state_path`` observes the same spacing.

    Args:
        state_path: File holding the next allowed attempt time (file and parent created on demand).
        min_interval_seconds: Minimum spacing between consecutive attempts across all holders.
        clock: Wall-clock seconds (``time.time``); monotonic clocks are not comparable across processes.
        sleep: Sleep function.

    Raises:
        ValueError: ``min_interval_seconds`` <= 0.
    """

    def __init__(
        self,
        state_path: Path,
        *,
        min_interval_seconds: float,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if isinstance(min_interval_seconds, bool) or float(min_interval_seconds) <= 0:
            raise ValueError(
                f"invalid min_interval_seconds {min_interval_seconds!r}: must be positive"
            )
        self._state_path = Path(state_path)
        self._min_interval = float(min_interval_seconds)
        self._clock = clock
        self._sleep = sleep

    @property
    def _lock_path(self) -> Path:
        return self._state_path.with_name(self._state_path.name + ".lock")

    def _read_next_allowed(self) -> float | None:
        try:
            raw = self._state_path.read_text(encoding="utf-8")
        except OSError:
            return None
        try:
            document = json.loads(raw)
        except ValueError:
            return None
        moment = document.get("next_allowed") if isinstance(document, dict) else None
        if isinstance(moment, bool) or not isinstance(moment, (int, float)):
            return None
        return float(moment)

    def _write_next_allowed(self, moment: float) -> None:
        tmp_path = self._state_path.with_name(
            f".{self._state_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"next_allowed": moment}))
        os.replace(tmp_path, self._state_path)

    def wait_turn(self) -> None:
        """Block until this caller holds the next slot, then reserve it."""
        lock_path = self._lock_path
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "w") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                now = self._clock()
                slot = now
                stored = self._read_next_allowed()
                if stored is not None and stored > slot:
                    slot = stored
                self._write_next_allowed(slot + self._min_interval)
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        delay = slot - self._clock()
        if delay > 0:
            self._sleep(delay)

def parse_retry_after(value: str | None, *, now: float | None = None) -> float | None:
    """Parse a ``Retry-After`` header value into seconds."""
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        moment = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    base = time.time() if now is None else now
    timestamp: float = moment.timestamp()
    base_value: float = float(base)
    delta: float = timestamp - base_value
    if delta < 0.0:
        return 0.0
    return delta


class HttpTransport:
    """Paced, ledgered, retrying HTTP for one provider credential.

    Every attempt (including retries) is paced by ``min_interval_seconds``
    across threads, recorded in the quota ledger before it is sent, and
    classified into the ``ProviderError`` tree. ``Retry-After`` (seconds or
    HTTP date) wins over the computed backoff when larger. Response bodies
    are never logged.
    """

    def __init__(
        self,
        *,
        provider: str,
        base_url: str,
        min_interval_seconds: float,
        retry: RetryPolicy,
        quota: QuotaGate | None,
        timeout_seconds: float,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        host_pacer: HostSlotGate | None = None,
        remaining_seconds: Callable[[], float] | None = None,
    ) -> None:
        self._provider = provider
        self._base_url = base_url.rstrip("/")
        self._min_interval = float(min_interval_seconds)
        self._retry = retry
        self._quota = quota
        self._timeout = float(timeout_seconds)
        self._session = session if session is not None else requests.Session()
        self._sleep = sleep
        self._monotonic = monotonic
        self._host_pacer = host_pacer
        self._remaining_seconds = remaining_seconds
        self._pace_lock = threading.Lock()
        self._last_attempt: float | None = None

    @property
    def provider(self) -> str:
        return self._provider

    def _pace(self, endpoint: str = "", previous_error: ProviderRetryableError | None = None) -> None:
        self._pace_local(endpoint, previous_error)
        # Host slot last, so the reserved slot is the moment closest to the send.
        if self._host_pacer is not None:
            self._host_pacer.wait_turn()

    def _pace_local(self, endpoint: str, previous_error: ProviderRetryableError | None) -> None:
        if self._min_interval <= 0:
            with self._pace_lock:
                self._last_attempt = self._monotonic()
            return
        with self._pace_lock:
            now = self._monotonic()
            if self._last_attempt is not None:
                wait = self._min_interval - (now - self._last_attempt)
                if wait > 0:
                    if self._remaining_seconds is not None and self._remaining_seconds() <= wait:
                        if previous_error is not None:
                            raise previous_error
                        raise ProviderRetryableError(
                            "request budget exhausted before pacing", provider=self._provider, endpoint=endpoint,
                        )
                    self._sleep(wait)
            self._last_attempt = self._monotonic()

    def _backoff(self, attempt: int) -> float:
        result: float = min(self._retry.base_backoff_seconds * (2**attempt), self._retry.max_backoff_seconds)
        return result

    def _log_retry(self, *, endpoint: str, attempt: int, cause: str) -> None:
        _LOG.warning(
            "[SYS] stage=http_retry provider=%s endpoint=%s attempt=%d/%d cause=%s",
            self._provider, endpoint, attempt + 1, self._retry.max_attempts, cause,
        )

    def _log_failed(self, *, endpoint: str, attempt: int, cause: str) -> None:
        _LOG.error(
            "[SYS] stage=http_failed provider=%s endpoint=%s attempts=%d cause=%s",
            self._provider, endpoint, attempt + 1, cause,
        )

    def _request_timeout(self, endpoint: str, previous_error: ProviderRetryableError | None) -> float | tuple[float, float]:
        if self._remaining_seconds is None:
            return self._timeout
        remaining = self._remaining_seconds()
        if remaining <= 0:
            if previous_error is not None:
                raise previous_error
            raise ProviderRetryableError("request budget exhausted", provider=self._provider, endpoint=endpoint)
        # requests has separate connect and read timeouts. The morning poll supervisor also limits total wall time.
        limit = min(self._timeout, remaining / 2)
        return (limit, limit)

    def _sleep_before_retry(
        self, *, attempt: int, retry_after: float | None, error: ProviderRetryableError,
    ) -> None:
        delay = self._backoff(attempt)
        if retry_after is not None and retry_after > delay:
            delay = retry_after
        if self._remaining_seconds is not None and self._remaining_seconds() <= delay:
            raise error
        if delay > 0:
            self._sleep(delay)

    def _send(
        self,
        method: str,
        endpoint: str,
        *,
        params: Mapping[str, str] | None = None,
        json_body: Mapping[str, object] | None = None,
        form_body: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        classify: ClassifyHook | None = None,
        error_classify: ClassifyHook | None = None,
    ) -> requests.Response:
        url = f"{self._base_url}/{endpoint.lstrip('/')}"
        last_error: ProviderRetryableError | None = None
        for attempt in range(self._retry.max_attempts):
            if self._remaining_seconds is not None:
                self._request_timeout(endpoint, last_error)
            if self._quota is not None:
                self._quota.acquire(endpoint=endpoint)
            self._pace(endpoint, last_error)
            timeout = self._request_timeout(endpoint, last_error)
            redirect: _RedirectOptions = {} if self._remaining_seconds is None else {"allow_redirects": False}
            try:
                if method == "GET":
                    response = self._session.get(
                        url, params=dict(params or {}), headers=dict(headers or {}), timeout=timeout, **redirect
                    )
                elif form_body is not None:
                    response = self._session.post(
                        url,
                        params=dict(params or {}),
                        data=dict(form_body),
                        headers=dict(headers or {}),
                        timeout=timeout,
                        **redirect,
                    )
                else:
                    response = self._session.post(
                        url,
                        params=dict(params or {}),
                        json=dict(json_body) if json_body is not None else None,  # type: ignore[arg-type]
                        headers=dict(headers or {}),
                        timeout=timeout,
                        **redirect,
                    )
            except requests.exceptions.RequestException as exc:
                # reason: adapter boundary — requests transport failure has no status to classify.
                last_error = ProviderRetryableError(
                    f"{self._provider} transport failed for {endpoint}: {exc}",
                    provider=self._provider,
                    endpoint=endpoint,
                )
                if attempt + 1 >= self._retry.max_attempts:
                    self._log_failed(endpoint=endpoint, attempt=attempt, cause=type(exc).__name__)
                    raise last_error from exc
                self._log_retry(endpoint=endpoint, attempt=attempt, cause=type(exc).__name__)
                last_error.__cause__ = exc
                self._sleep_before_retry(attempt=attempt, retry_after=None, error=last_error)
                continue
            if response.status_code == 200:
                if classify is not None:
                    try:
                        classify(response)
                    except ProviderRetryableError as exc:
                        if attempt + 1 >= self._retry.max_attempts:
                            self._log_failed(endpoint=endpoint, attempt=attempt, cause="classify")
                            raise
                        self._log_retry(endpoint=endpoint, attempt=attempt, cause="classify")
                        self._sleep_before_retry(attempt=attempt, retry_after=None, error=exc)
                        continue
                    except ProviderQuotaExhaustedError:
                        if self._quota is not None:
                            with contextlib.suppress(ProviderQuotaExhaustedError):
                                self._quota.record_rate_limit(endpoint=endpoint, retry_after=None)
                        raise
                    except ProviderTerminalError:
                        raise
                return response
            retry_after = parse_retry_after((getattr(response, "headers", None) or {}).get("Retry-After"))
            if error_classify is not None:
                try:
                    error_classify(response)
                except ProviderRetryableError as exc:
                    if attempt + 1 >= self._retry.max_attempts:
                        self._log_failed(endpoint=endpoint, attempt=attempt, cause="classify")
                        raise
                    self._log_retry(endpoint=endpoint, attempt=attempt, cause="classify")
                    self._sleep_before_retry(attempt=attempt, retry_after=None, error=exc)
                    continue
                except (ProviderTerminalError, ProviderQuotaExhaustedError):
                    raise
            if response.status_code in self._retry.retry_statuses:
                if response.status_code == 429 and self._quota is not None:
                    with contextlib.suppress(ProviderQuotaExhaustedError):
                        self._quota.record_rate_limit(endpoint=endpoint, retry_after=retry_after)
                last_error = ProviderRetryableError(
                    f"{self._provider} HTTP {response.status_code} for {endpoint}",
                    provider=self._provider,
                    endpoint=endpoint,
                )
                cause = f"http_{response.status_code}"
                if attempt + 1 >= self._retry.max_attempts:
                    self._log_failed(endpoint=endpoint, attempt=attempt, cause=cause)
                    raise last_error
                self._log_retry(endpoint=endpoint, attempt=attempt, cause=cause)
                self._sleep_before_retry(attempt=attempt, retry_after=retry_after, error=last_error)
                continue
            if 400 <= response.status_code < 500:
                raise ProviderTerminalError(
                    f"{self._provider} HTTP {response.status_code} for {endpoint}",
                    provider=self._provider,
                    endpoint=endpoint,
                )
            raise ProviderTerminalError(
                f"{self._provider} HTTP {response.status_code} for {endpoint}",
                provider=self._provider,
                endpoint=endpoint,
            )
        assert last_error is not None  # pragma: no cover - loop always returns or raises
        raise last_error  # pragma: no cover - loop always returns or raises

    def get(
        self,
        endpoint: str,
        params: Mapping[str, str],
        *,
        headers: Mapping[str, str] | None = None,
        classify: ClassifyHook | None = None,
        error_classify: ClassifyHook | None = None,
    ) -> requests.Response:
        """Send one ledgered GET with bounded retries."""
        return self._send(
            "GET", endpoint, params=params, headers=headers, classify=classify, error_classify=error_classify
        )

    def post(
        self,
        endpoint: str,
        json_body: Mapping[str, object],
        *,
        headers: Mapping[str, str] | None = None,
        classify: ClassifyHook | None = None,
        error_classify: ClassifyHook | None = None,
    ) -> requests.Response:
        """Send one ledgered POST with bounded retries."""
        return self._send(
            "POST",
            endpoint,
            json_body=json_body,
            headers=headers,
            classify=classify,
            error_classify=error_classify,
        )

    def post_form(
        self,
        endpoint: str,
        form: Mapping[str, str],
        *,
        headers: Mapping[str, str] | None = None,
        classify: ClassifyHook | None = None,
        error_classify: ClassifyHook | None = None,
    ) -> requests.Response:
        """Send one ledgered form-encoded POST with bounded retries."""
        return self._send(
            "POST",
            endpoint,
            form_body=form,
            headers=headers,
            classify=classify,
            error_classify=error_classify,
        )
