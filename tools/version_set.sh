#!/usr/bin/env sh
# Give the workspace the version of a build between releases (the nightly): its binaries then say which build they
# are. For the build's own checkout; the version is never committed.
#   sh tools/version_set.sh 0.27.0-nightly.20270131+1a2b3c4
set -e
cd "$(dirname "$0")/.."
id='[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*'
echo "$1" | grep -qE "^[0-9]+\.[0-9]+\.[0-9]+(-$id)?(\+$id)?\$" || { echo "not a version: $1" >&2; exit 1; }
awk -v v="$1" '
  !done && /^version = "/ { print "version = \"" v "\""; done = 1; next }
  { print }
' Cargo.toml > Cargo.toml.new && mv Cargo.toml.new Cargo.toml
grep '^version = ' Cargo.toml | head -n 1
