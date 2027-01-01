#!/bin/sh
# Runs the Kotlin binding on the connected device or emulator: smoke.sh MODEL.scorert
# Needs build.sh first, ANDROID_HOME, kotlinc (KOTLINC, KOTLIN_STDLIB) and adb. Cleans up after itself.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
model=$1
kotlinc=${KOTLINC:-kotlinc}
# kotlinc is often a symlink into its install, so follow it to find the library next to it.
stdlib=${KOTLIN_STDLIB:-$(dirname "$(readlink -f "$(command -v "$kotlinc")")")/../lib/kotlin-stdlib.jar}
d8=$(ls "${ANDROID_HOME:?set ANDROID_HOME}"/build-tools/*/d8 | sort -V | tail -1)
out=$(mktemp -d)
dir=/data/local/tmp/scorert-smoke
trap 'rm -rf "$out"; adb shell rm -rf $dir' EXIT

"$kotlinc" "$here/smoke/Smoke.kt" "$here/src/main/kotlin/com/safecircle/scorert/ScoreRT.kt" -d "$out/smoke.jar"
"$d8" --min-api 24 --output "$out" "$out/smoke.jar" "$stdlib"
abi=$(adb shell getprop ro.product.cpu.abi | tr -d '\r')
adb shell mkdir -p $dir
adb push "$out/classes.dex" "$here/src/main/jniLibs/$abi/libscorert.so" "$model" $dir/ >/dev/null
adb shell "CLASSPATH=$dir/classes.dex app_process -Djava.library.path=$dir $dir SmokeKt $dir/$(basename "$model")"
