#!/bin/sh
# Builds libscorert.so for the ABIs LiteRT-LM ships (arm64-v8a, x86_64) into src/main/jniLibs, for
# Android 7 (API 24) and up. Needs ANDROID_NDK_HOME and the two rustup targets. Arguments go to cargo:
# `build.sh --features gpu` adds the GPU backend.
set -eu
cd "$(dirname "$0")/../.."
bin=$(echo "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}"/toolchains/llvm/prebuilt/*/bin)
for pair in aarch64-linux-android:arm64-v8a x86_64-linux-android:x86_64; do
    target=${pair%:*}
    abi=${pair#*:}
    linker=CARGO_TARGET_$(echo "$target" | tr 'a-z-' 'A-Z_')_LINKER
    env "$linker=$bin/${target}24-clang" cargo build --release --locked --lib --target "$target" "$@"
    mkdir -p "bindings/android/src/main/jniLibs/$abi"
    cp "target/$target/release/libscorert.so" "bindings/android/src/main/jniLibs/$abi/"
done
