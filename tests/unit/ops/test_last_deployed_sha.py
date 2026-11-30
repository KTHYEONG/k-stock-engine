"""Deploy gate base: a runtime commit whose own run failed must still deploy with the next push."""

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / ".github" / "scripts" / "last_deployed_sha.sh"
WORKFLOW = REPO / ".github" / "workflows" / "deploy.yml"

FAKE_GH = """#!/usr/bin/env bash
if [ "$1 $2" = "run list" ]; then
  [ "${FAKE_LIST_RC:-0}" = 0 ] || exit 1
  printf '%s' "$FAKE_RUNS"
  exit 0
fi
if [ "$1 $2" = "run view" ]; then
  var="FAKE_DEPLOY_$3"
  printf '%s\\n' "${!var:-skipped}"
  exit 0
fi
exit 3
"""


def _run(tmp_path: Path, **env: str) -> subprocess.CompletedProcess[str]:
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    gh = bindir / "gh"
    gh.write_text(FAKE_GH, encoding="utf-8")
    gh.chmod(0o755)
    base_env = {"PATH": f"{bindir}:{os.environ['PATH']}", "HOME": str(tmp_path)}
    return subprocess.run(  # noqa: S603 - fixed argv; gh is a local fake
        ["/bin/bash", str(SCRIPT), "owner/repo"],
        env={**base_env, **env},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_skips_runs_whose_deploy_job_was_skipped(tmp_path) -> None:
    # Newest successful run was a tests-only push (deploy skipped); the one before it really deployed.
    result = _run(
        tmp_path,
        FAKE_RUNS="300 cccc\n200 bbbb\n100 aaaa\n",
        FAKE_DEPLOY_200="success",
        FAKE_DEPLOY_100="success",
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "bbbb"


def test_no_successful_deploy_is_unknown(tmp_path) -> None:
    result = _run(tmp_path, FAKE_RUNS="300 cccc\n200 bbbb\n")
    assert result.returncode == 2
    assert result.stdout == ""


def test_empty_listing_is_unknown(tmp_path) -> None:
    result = _run(tmp_path, FAKE_RUNS="")
    assert result.returncode == 2
    assert result.stdout == ""


def test_api_failure_is_unknown(tmp_path) -> None:
    result = _run(tmp_path, FAKE_RUNS="300 cccc\n", FAKE_LIST_RC="1", FAKE_DEPLOY_300="success")
    assert result.returncode == 2
    assert result.stdout == ""


def test_changes_gate_diffs_against_last_deployed_commit() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    assert "github.event.before" not in workflow
    assert 'bash .github/scripts/last_deployed_sha.sh "$GITHUB_REPOSITORY"' in workflow
    assert 'bash .github/scripts/runtime_changed.sh "$base" "$GITHUB_SHA"' in workflow
