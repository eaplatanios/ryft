#!/usr/bin/env bash
# Decides whether the deploy job of `.github/workflows/docs.yaml` may publish the site of a commit. Takes the commit that
# is the head of `main` now, the commit of the run and the run attempt.
#
# A run that waited may hold an older commit than the one that `main` has now, and it must not replace a newer site.
# Running the deploy job again by hand is how the owner rolls the site back, so a later attempt only warns.
# `check_deploy_revision_test.sh` runs each case.
set -euo pipefail

[[ $# == 3 ]] || { echo "usage: $0 HEAD SHA ATTEMPT" >&2; exit 2; }
head=$1
sha=$2
attempt=$3

[[ "$head" =~ ^[0-9a-f]{40}$ ]] || { echo "::error::could not read the head of main"; exit 1; }
if [[ "$head" == "$sha" ]]; then
  echo "$sha is the head of main."
elif [[ "$attempt" == "1" ]]; then
  echo "::error::main is at $head now, so the site of $sha is not deployed. The run of $head deploys."
  exit 1
else
  echo "::warning::main is at $head. Attempt $attempt deploys the older $sha, as a rollback does."
fi
