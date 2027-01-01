#!/bin/sh
# Packs a release archive, dist/scorert-VERSION-NAME.tar.gz: package.sh NAME DIR. The licence files go in every
# archive; THIRD-PARTY-LICENSES.txt comes from `cargo about generate --locked about.hbs`.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' "$root/Cargo.toml" | head -1)
stage=scorert-$version-$1
mkdir -p "$root/dist/$stage"
cp -R "$2/." "$root/dist/$stage/"
cp "$root/LICENSE" "$root/NOTICE" "$root/THIRD-PARTY-LICENSES.txt" "$root/dist/$stage/"
tar -C "$root/dist" -czf "$root/dist/$stage.tar.gz" "$stage"
rm -rf "${root:?}/dist/$stage"
