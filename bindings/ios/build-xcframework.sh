#!/bin/sh
# Builds ScoreRT.xcframework for iOS devices and Apple silicon simulators. Needs macOS with Xcode and
# the aarch64-apple-ios and aarch64-apple-ios-sim rustup targets.
set -eu
cd "$(dirname "$0")/../.."
headers=$(mktemp -d)
trap 'rm -rf "$headers"' EXIT
cp include/scorert.h bindings/ios/module.modulemap "$headers/"
for target in aarch64-apple-ios aarch64-apple-ios-sim; do
    cargo rustc --release --lib --target "$target" --crate-type staticlib
done
rm -rf bindings/ios/ScoreRT.xcframework
xcodebuild -create-xcframework \
    -library target/aarch64-apple-ios/release/libscorert.a -headers "$headers" \
    -library target/aarch64-apple-ios-sim/release/libscorert.a -headers "$headers" \
    -output bindings/ios/ScoreRT.xcframework
