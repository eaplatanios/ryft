#!/usr/bin/env bash
# Runs `check_deploy_revision.sh` for each case of the deploy decision and checks its exit code and message.
set -euo pipefail

script="$(dirname "$0")/check_deploy_revision.sh"
head=1111111111111111111111111111111111111111
stale=2222222222222222222222222222222222222222
failures=0

# Runs the script with the given arguments and expects the exit code `expected` and output that contains `message`.
expect() {
  local expected=$1 message=$2
  shift 2
  local output code=0
  output=$(bash "$script" "$@" 2>&1) || code=$?
  if [[ "$code" != "$expected" || "$output" != *"$message"* ]]; then
    echo "FAILED: with $*, expected exit code $expected and '$message', got exit code $code and '$output'"
    failures=$((failures + 1))
  else
    echo "ok: $*"
  fi
}

expect 0 "$head is the head of main." "$head" "$head" 1
expect 0 "$head is the head of main." "$head" "$head" 3
expect 1 "::error::main is at $head now, so the site of $stale is not deployed." "$head" "$stale" 1
expect 0 "::warning::main is at $head. Attempt 2 deploys the older $stale, as a rollback does." "$head" "$stale" 2
expect 1 "::error::could not read the head of main" "" "$stale" 1
expect 1 "::error::could not read the head of main" "not-a-commit" "$stale" 2
expect 2 "usage:" "$head" "$stale"

[[ "$failures" == 0 ]] || { echo "$failures cases failed"; exit 1; }
echo "all cases passed"
