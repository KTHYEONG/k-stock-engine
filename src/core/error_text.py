"""Compact, credential-free rendering of exception chains for journals and events."""

from __future__ import annotations

import re
from typing import Final

_BEARER_RE: Final[re.Pattern[str]] = re.compile(r"(Bearer\s+)[^\s\"'`,;}\]]+", re.IGNORECASE)
_CRED_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?P<prefix>(?<![\w.\-])["']?[\w.\-]*(?:key|secret|password|token)["']?[ \t]*(?:=>|:|=)[ \t]*)"""
    r"""(?P<value>"(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*'|[^\s"'`,;}\]]+)""",
    re.IGNORECASE,
)
_NEWLINE_RE: Final[re.Pattern[str]] = re.compile(r"[\r\n]+")
_MASK: Final[str] = "***"


def error_signature(exc: BaseException, *, max_depth: int = 3) -> str:
    """Class names along the cause chain, outermost first, joined by ``<``."""
    names: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and len(names) < max_depth and id(current) not in seen:
        seen.add(id(current))
        names.append(type(current).__name__)
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None
    return "<".join(names)


def redact_credentials(text: str) -> str:
    """Mask bearer tokens and credential-shaped ``key=value`` / ``key: value`` pairs."""
    masked = _BEARER_RE.sub(r"\1" + _MASK, text)
    return _CRED_RE.sub(lambda match: match.group("prefix") + _MASK, masked)


def error_message(exc: BaseException, *, limit: int = 1000) -> str:
    """Redacted single-line ``str(exc)``, cut to ``limit`` characters with a count of what was dropped."""
    text = _NEWLINE_RE.sub(" ", redact_credentials(str(exc)))
    if len(text) <= limit:
        return text
    return f"{text[:limit]}...(+{len(text) - limit} chars)"


def error_detail(exc: BaseException, *, limit: int = 1000) -> str:
    """``<signature>: <message>`` for a single journal field."""
    return f"{error_signature(exc)}: {error_message(exc, limit=limit)}"
