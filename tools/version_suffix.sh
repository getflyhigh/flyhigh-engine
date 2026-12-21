#!/usr/bin/env sh
# Give the workspace version build metadata, X.Y.Z+<suffix>, for a build between releases (the nightly): its binaries
# then say which commit they are. For the build's own checkout; the suffix is never committed.
#   sh tools/version_suffix.sh nightly.20270131.1a2b3c4
set -e
cd "$(dirname "$0")/.."
echo "$1" | grep -qE '^[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*$' || { echo "not build metadata: $1" >&2; exit 1; }
awk -v s="$1" '
  !done && /^version = "/ { sub(/"$/, "+" s "\""); done = 1 }
  { print }
' Cargo.toml > Cargo.toml.new && mv Cargo.toml.new Cargo.toml
grep '^version = ' Cargo.toml | head -n 1
