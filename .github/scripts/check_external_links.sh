#!/usr/bin/env bash
# Requests every external link of the given Markdown files and fails when one of them is broken. Without arguments, it
# checks the guide, the READMEs, the USAGE files, the changelogs and `CONTRIBUTING.md`.
#
# A link is broken when its server answers with an error or cannot be reached after several attempts. An answer of 401,
# 403 or 429 only warns, because servers also refuse automated requests to pages that a reader can open. Fragments are
# not checked. `ryft-docs` checks the links within the repository and the site.
# `check_external_links_test.sh` runs each case.
set -euo pipefail

# Prints the status of the URL `$1`, a space and the URL. `000` means that no server answered.
request() {
  local options=(--silent --location --output /dev/null --write-out '%{http_code}' --connect-timeout 15 --max-time 60
    --user-agent 'Mozilla/5.0 (compatible; link-check)' --header 'Accept: text/html,*/*')
  local status attempt
  for attempt in 1 2 3; do
    # Some servers reject `HEAD`, so a second request reads the start of the page instead.
    status=$(curl "${options[@]}" --head "$1") || status=000
    [[ "$status" == 2?? ]] || status=$(curl "${options[@]}" --range 0-1023 "$1") || status=000
    case "$status" in
      # Another attempt does not change these answers.
      2?? | 401 | 403 | 404 | 410) break ;;
    esac
    [[ "$attempt" == 3 ]] || sleep "$((attempt * ${RETRY_SECONDS:-20}))"
  done
  echo "$status $1"
}
export -f request

if [[ $# == 0 ]]; then
  files=()
  while IFS= read -r file; do
    files+=("$file")
  done < <(git ls-files 'docs/src/*.md' '*README.md' '*USAGE.md' '*CHANGELOG.md' CONTRIBUTING.md)
  set -- "${files[@]}"
fi

# Each line of `links` holds a file and a URL. Punctuation that ends a sentence is not part of a URL. URLs that hold a
# placeholder, such as `https://docs.rs/<package>`, and the addresses of local examples, whose host has no dot or is an
# IP address, are left out.
links=$(grep -HoE "https?://[^][:space:])\"'\`>|]+" "$@" \
  | sed -E 's/^([^:]*):/\1 /; s/#.*$//; s/[.,;:]+$//' \
  | grep -vE '[<{$*]' \
  | grep -E ' https?://[^/:]+\.[A-Za-z]+([:/]|$)' \
  | sort -u) || true
[[ -n "$links" ]] || { echo "::error::found no external links"; exit 1; }

urls=$(cut -d ' ' -f 2 <<< "$links" | sort -u)
results=$(xargs -P 8 -I {} bash -c 'request "$1"' _ {} <<< "$urls" | sort)

broken=0
refused=0
while read -r status url; do
  places=$(awk -v url="$url" '$2 == url { printf "%s%s", separator, $1; separator = ", " }' <<< "$links")
  case "$status" in
    2??) ;;
    401 | 403 | 429)
      refused=$((refused + 1))
      echo "::warning::$url answers $status, so it was not checked ($places)"
      ;;
    *)
      broken=$((broken + 1))
      echo "::error::$url answers $status ($places)"
      ;;
  esac
done <<< "$results"

echo "checked $(wc -l <<< "$urls" | tr -d ' ') links: $broken broken, $refused refused"
[[ "$broken" == 0 ]]
