#!/bin/sh
# Builds the wasm package (simd128, one thread) into bindings/web/pkg. Needs wasm-pack.
set -eu
cd "$(dirname "$0")/../.."
# Stripping would remove the list of wasm features the build uses, and wasm-opt then rejects the SIMD code.
CARGO_PROFILE_RELEASE_STRIP=false wasm-pack build --release --target web --out-dir bindings/web/pkg --out-name scorert -- --locked
