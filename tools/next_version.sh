#!/usr/bin/env sh
# The version the next release gets: the next minor when the changelog's Unreleased section adds, changes, deprecates
# or removes something, else the next patch. release_prepare.sh makes that release; a nightly build is named after it.
set -e
cd "$(dirname "$0")/.."
old=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)
major=${old%%.*}
rest=${old#*.}
minor=${rest%%.*}
patch=${rest#*.}
if awk '/^## \[Unreleased\]/ { p = 1; next } /^## \[/ { p = 0 } p' CHANGELOG.md | grep -qE '^### (Added|Changed|Deprecated|Removed)'; then
  echo "$major.$((minor + 1)).0"
else
  echo "$major.$minor.$((patch + 1))"
fi
