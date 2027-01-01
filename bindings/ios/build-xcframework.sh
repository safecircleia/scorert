#!/bin/sh
# Builds ScoreRT.xcframework for iOS devices and for Apple silicon and Intel simulators. Needs macOS with
# Xcode and the aarch64-apple-ios, aarch64-apple-ios-sim and x86_64-apple-ios rustup targets.
set -eu
cd "$(dirname "$0")/../.."
export IPHONEOS_DEPLOYMENT_TARGET=15.0
headers=$(mktemp -d)
simulator=$(mktemp -d)
trap 'rm -rf "$headers" "$simulator"' EXIT
# The module map is not next to Package.swift: SwiftPM would take the folder for a system library and ignore its targets.
cp include/scorert.h bindings/ios/Headers/module.modulemap "$headers/"
for target in aarch64-apple-ios aarch64-apple-ios-sim x86_64-apple-ios; do
    cargo rustc --release --locked --lib --target "$target" --crate-type staticlib
done
lipo -create target/aarch64-apple-ios-sim/release/libscorert.a target/x86_64-apple-ios/release/libscorert.a \
    -output "$simulator/libscorert.a"
rm -rf bindings/ios/ScoreRT.xcframework
xcodebuild -create-xcframework \
    -library target/aarch64-apple-ios/release/libscorert.a -headers "$headers" \
    -library "$simulator/libscorert.a" -headers "$headers" \
    -output bindings/ios/ScoreRT.xcframework
