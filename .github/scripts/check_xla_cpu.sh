#!/usr/bin/env bash
# The build script verifies the archive checksum and downloads from the upstream repository even in forks.
set -euo pipefail

commit=$(sed -n 's/^XLA_COMMIT = "\([0-9a-f]\{40\}\)"$/\1/p' crates/ryft-xla-sys/MODULE.bazel)
[[ "$commit" =~ ^[0-9a-f]{40}$ ]] || { echo "::error::invalid XLA commit identifier"; exit 1; }
build=$(sed -n 's/^XLA_BUILD = "\([0-9]*\)"$/\1/p' crates/ryft-xla-sys/MODULE.bazel)
[[ "$build" =~ ^[1-9][0-9]*$ ]] || { echo "::error::invalid XLA build number"; exit 1; }
tag="ryft-xla-sys-$commit-$build"
archive=ryft-xla-sys-linux-amd64-cpu.tar.gz
assets=$(gh release view "$tag" --repo eaplatanios/ryft --json assets --jq '.assets[].name') || {
  echo "::error::Could not read release $tag. Check the XLA pin and the published native archives."
  exit 1
}
if ! grep -Fxq "$archive" <<< "$assets"; then
  echo "::error::$tag has no $archive. Publish the native archives for this XLA pin first."
  exit 1
fi

# A failed download or checksum mismatch also triggers a source build. Do not spend hours building XLA in CPU CI.
bin=$(mktemp -d "$RUNNER_TEMP/ryft-cpu.XXXXXXXX")
cat > "$bin/bazel" <<EOF
#!/bin/sh
echo "CPU CI requires the verified $archive from $tag. Check the download and checksum above." >&2
exit 1
EOF
chmod +x "$bin/bazel"
echo "$bin" >> "$GITHUB_PATH"
