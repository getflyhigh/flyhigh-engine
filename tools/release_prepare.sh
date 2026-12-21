#!/usr/bin/env sh
# Turn the changelog's Unreleased section into a release: the dated heading, the version in Cargo.toml and Cargo.lock,
# and the places that quote it. Prints the new version, or nothing when Unreleased has no entries. The version is the
# one given, else the next minor when Unreleased adds, changes, deprecates or removes something, else the next patch.
# .github/workflows/release-pr.yml runs this on Mondays and opens the pull request; by hand:
#   sh tools/release_prepare.sh [X.Y.Z]
set -e
cd "$(dirname "$0")/.."

old=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)
notes=$(awk '/^## \[Unreleased\]/ { p = 1; next } /^## \[/ { p = 0 } p' CHANGELOG.md)
echo "$notes" | grep -q '^- ' || exit 0

new=$1
if [ -z "$new" ]; then
  major=${old%%.*}
  rest=${old#*.}
  minor=${rest%%.*}
  patch=${rest#*.}
  if echo "$notes" | grep -qE '^### (Added|Changed|Deprecated|Removed)'; then
    new="$major.$((minor + 1)).0"
  else
    new="$major.$minor.$((patch + 1))"
  fi
fi
echo "$new" | grep -qE '^[0-9]+\.[0-9]+\.[0-9]+$' || { echo "not a version: $new" >&2; exit 1; }
if grep -qF "## [$new]" CHANGELOG.md; then
  echo "the changelog already has $new" >&2
  exit 1
fi

awk -v o="$old" -v n="$new" '
  !done && $0 == "version = \"" o "\"" { print "version = \"" n "\""; done = 1; next }
  { print }
' Cargo.toml > Cargo.toml.new && mv Cargo.toml.new Cargo.toml

# only the workspace's crates: another crate in the lock file can carry the same number
awk -v o="$old" -v n="$new" '
  ours && $0 == "version = \"" o "\"" { print "version = \"" n "\""; ours = 0; next }
  { ours = ($0 ~ /^name = "flyhigh-/); print }
' Cargo.lock > Cargo.lock.new && mv Cargo.lock.new Cargo.lock

quoted=$(echo "$old" | sed 's/\./\\./g')
for f in crates/flyhigh-capi/include/flyhigh.h crates/flyhigh-capi/src/host.rs docs/api-c.md; do
  sed "s/\"$quoted\"/\"$new\"/g" "$f" > "$f.new" && mv "$f.new" "$f"
done

awk -v n="$new" -v d="$(date -u +%Y-%m-%d)" '
  /^## \[Unreleased\]/ { print; print ""; print "## [" n "] - " d; next }
  { print }
' CHANGELOG.md > CHANGELOG.md.new && mv CHANGELOG.md.new CHANGELOG.md

echo "$new"
