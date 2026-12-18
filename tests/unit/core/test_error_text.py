from __future__ import annotations

from requests.exceptions import ReadTimeout

from src.core.error_text import error_detail, error_message, error_signature, redact_credentials


class ProviderRetryableError(RuntimeError):
    pass


def test_signature_walks_cause_chain() -> None:
    timeout = ReadTimeout("read timed out")
    timeout.__context__ = TimeoutError("socket")
    exc = ProviderRetryableError("transport failed")
    exc.__cause__ = timeout
    assert error_signature(exc) == "ProviderRetryableError<ReadTimeout<TimeoutError"


def test_signature_respects_suppressed_context_and_depth() -> None:
    suppressed = KeyError("x")
    suppressed.__context__ = ValueError("handled")
    suppressed.__suppress_context__ = True
    assert error_signature(suppressed) == "KeyError"

    chained = ValueError("a")
    chained.__cause__ = OSError("root")
    assert error_signature(chained) == "ValueError<OSError"

    exc: BaseException = RuntimeError("deep")
    for depth in range(5):
        nxt = type(f"Link{depth}", (Exception,), {})("x")
        nxt.__cause__ = exc
        exc = nxt
    assert len(error_signature(exc).split("<")) == 3


def test_signature_cycle_safe() -> None:
    first = ValueError("first")
    second = KeyError("second")
    first.__context__ = second
    second.__context__ = first
    assert error_signature(first) == "ValueError<KeyError"


def test_message_redacts_before_cut() -> None:
    text = "x" * 1400 + " url: /api/list.json?crtfc_key=abcdef123456&bgn_de=20261218\nnext line"
    message = error_message(RuntimeError(text), limit=1000)

    cleaned = "x" * 1400 + " url: /api/list.json?crtfc_key=*** next line"
    assert message == cleaned[:1000] + f"...(+{len(cleaned) - 1000} chars)"
    assert "abcdef123456" not in message
    assert "\n" not in message


def test_short_message_is_not_cut_and_detail_joins_signature() -> None:
    exc = ProviderRetryableError("Bearer tok123 failed")
    assert error_message(exc) == "Bearer *** failed"
    assert error_detail(exc) == "ProviderRetryableError: Bearer *** failed"


def test_redact_credentials_masks_key_value_pairs() -> None:
    assert redact_credentials("token: abc") == "token: ***"
    assert redact_credentials('{"api_secret": "zz"}') == '{"api_secret": ***}'
    assert redact_credentials("plain text stays") == "plain text stays"
