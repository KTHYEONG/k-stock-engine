#!/usr/bin/env bash
# Print the head SHA of the newest deploy.yml run on main whose `deploy` job succeeded.
# The changes gate diffs a push against this commit, not github.event.before: a runtime commit whose
# own run failed (tests) is otherwise never deployed when the fixing push touches only tests
# (2026-11-29: krx 76679d7 and kca 57178f57 stayed off the VPS behind test-only follow-up pushes).
# Usage: last_deployed_sha.sh OWNER/REPO   (GH_TOKEN with actions:read)
#   exit 0  SHA on stdout
#   exit 2  no successful deploy among the scanned runs, or the API failed (callers treat it as runtime)
# Byte-identical in krx-alpha, k-closing-alpha and k-stock-engine.
set -uo pipefail
repo="${1:-}"
scan="${LAST_DEPLOYED_SCAN:-30}"
[ -n "$repo" ] || exit 2
if ! runs="$(gh run list -R "$repo" -w deploy.yml -b main -s success -L "$scan" \
  --json databaseId,headSha -q '.[] | "\(.databaseId) \(.headSha)"')"; then
  exit 2
fi
while read -r id sha; do
  [ -n "${id:-}" ] || continue
  if ! conclusion="$(gh run view "$id" -R "$repo" --json jobs \
    -q '.jobs[] | select(.name == "deploy") | .conclusion')"; then
    exit 2
  fi
  if [ "$conclusion" = "success" ]; then
    echo "$sha"
    exit 0
  fi
done <<< "$runs"
exit 2
