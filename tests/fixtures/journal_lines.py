"""Contract for stage-timing journal lines that existing journal consumers must not misread."""
from __future__ import annotations

import re
from typing import Final

# deploy/ops/kse_probe_host.py greps journals for these tokens and src/ops/alerts.py::failure_cause treats any
# line matching error|exception|traceback|critical|fatal|fail as the failure cause.
FORBIDDEN_TOKENS: Final = (
    "status=", "phase=", "gate=", "done=", "source_session=", "rejects=", "stage=krx_poll", "stage=dbsec_reconcile",
    "skipped_blocked", "ledger replay", "error", "exception", "traceback", "critical", "fatal", "fail",
    "IGW00201", "EGW00201", "TokenIssueThrottled", "TokenStoreLockTimeout", "SCHEMA_INVALID", "LEGACY_FALLBACK",
)
_TIMING_LINE: Final = re.compile(r"\[(?:DATA|SYS)\] stage=[a-z_]+( [a-z_]+=[A-Za-z0-9_.:-]+)+")


def assert_timing_line_safe(message: str) -> None:
    """One short key=value line with a category tag and none of the tokens other tooling reacts to."""
    assert _TIMING_LINE.fullmatch(message), message
    lowered = message.lower()
    for token in FORBIDDEN_TOKENS:
        assert token.lower() not in lowered, (token, message)
