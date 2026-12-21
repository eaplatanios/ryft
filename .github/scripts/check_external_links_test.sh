#!/usr/bin/env bash
# Runs `check_external_links.sh` with a `curl` that answers from the URL and checks its exit code and output.
set -euo pipefail

script="$(cd "$(dirname "$0")" && pwd)/check_external_links.sh"
directory=$(mktemp -d)
trap 'rm -rf "$directory"' EXIT
failures=0

# Answers with the status that the URL ends in. `/get/<status>` rejects `HEAD`, and `/down` does not answer.
mkdir "$directory/bin"
cat > "$directory/bin/curl" <<'STUB'
#!/usr/bin/env bash
url="${*: -1}"
echo "$url" >> "$REQUESTS"
case "$url" in
  */down) printf 000; exit 7 ;;
  */get/*) [[ " $* " != *" --head "* ]] || { printf 405; exit 0; } ;;
esac
printf '%s' "${url##*/}"
STUB
chmod +x "$directory/bin/curl"

# Checks a page that contains `text` and expects the exit code `expected`, output that contains `message` and
# `requests` requests.
expect() {
  local expected=$1 message=$2 requests=$3 text=$4
  local output count code=0
  printf '%s\n' "$text" > "$directory/page.md"
  : > "$directory/requests"
  output=$(cd "$directory" && PATH="$directory/bin:$PATH" REQUESTS="$directory/requests" RETRY_SECONDS=0 \
    bash "$script" page.md 2>&1) || code=$?
  count=$(wc -l < "$directory/requests" | tr -d ' ')
  if [[ "$code" != "$expected" || "$output" != *"$message"* || "$count" != "$requests" ]]; then
    echo "FAILED: '$text': expected exit code $expected, '$message' and $requests requests, got exit code $code," \
      "'$output' and $count requests"
    failures=$((failures + 1))
  else
    echo "ok: $text"
  fi
}

expect 0 "checked 1 links: 0 broken, 0 refused" 1 "[a](https://a.com/200) and <https://a.com/200#part>."
expect 0 "checked 2 links: 0 broken, 0 refused" 2 'See https://a.com/200, <a href="https://b.com/200">b</a>.'
expect 0 "checked 1 links: 0 broken, 0 refused" 2 "[a](https://a.com/get/200)"
expect 1 "::error::https://a.com/404 answers 404 (page.md)" 2 "[a](https://a.com/404)"
expect 1 "::error::https://a.com/503 answers 503 (page.md)" 6 "[a](https://a.com/503)"
expect 1 "::error::https://a.com/down answers 000 (page.md)" 6 "[a](https://a.com/down)"
expect 0 "::warning::https://a.com/403 answers 403, so it was not checked (page.md)" 2 "[a](https://a.com/403)"
expect 0 "checked 1 links: 0 broken, 1 refused" 6 "[a](https://a.com/429)"
expect 1 "::error::found no external links" 0 \
  "http://localhost:80/ https://node-a:9000 http://127.0.0.1:1/ https://a.com/<b>"

[[ "$failures" == 0 ]] || { echo "$failures cases failed"; exit 1; }
echo "all cases passed"
