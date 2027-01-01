#!/bin/sh
# Runs ScoreRT on physical phones with Google Cloud's Developer Device Platform (Device Run):
#
#   scripts/devices.sh OUT_DIR DEVICE[,DEVICE...] REQUESTS.jsonl MODEL.scorert...
#
# Each phone runs the parity tests, the Kotlin binding and the timings of scripts/on-device.sh. Results land
# in OUT_DIR/<session>/, where scripts/devices_report.py compares each phone's decisions with this machine's
# and fails on any difference. Device minutes are billed to your gcloud project: see "Development" in the README.
#
# DEVICE is an id from `gcloud beta device-run devices list`. REQUESTS holds one request per line. A MODEL may
# be a gs:// path; then this machine's replies to it must already be in OUT_DIR/host-<file name>.jsonl.
# OUT_DIR must be outside the repository, as it holds the models' replies.
# Needs gcloud (logged in, with the alpha and beta commands), ANDROID_NDK_HOME, ANDROID_HOME, kotlinc (KOTLINC,
# KOTLIN_STDLIB, as for bindings/android/smoke.sh) and the aarch64-linux-android Rust target.
# SWEEP (thread counts to time first, such as 2,8; default 0, the runtime's own choice) and TIMEOUT (per
# phone, default 25m) change the run. A slow phone needs fewer requests or a longer TIMEOUT.
set -eu
[ $# -ge 4 ] || { sed -n '2,/^set/p' "$0" | sed '$d' >&2; exit 2; }
mkdir -p "$1"
out=$(cd "$1" && pwd) devices=$2 requests=$(readlink -f "$3")
shift 3
root=$(cd "$(dirname "$0")/.." && pwd)
case $out/ in "$root"/*) echo "OUT_DIR must be outside the repository" >&2; exit 2 ;; esac
# The models stay separate arguments, so that a path with a space survives.
for m; do
    shift
    case $m in gs://*) ;; *) m=$(readlink -f "$m") ;; esac
    set -- "$@" "$m"
done
cd "$root"

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
linker=$(echo "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}"/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android24-clang)
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$linker" CARGO_TARGET_DIR="$root/target"
cargo build --release --locked
cargo build --release --locked --target aarch64-linux-android
tests=$(cargo test --release --locked --no-run --lib --target aarch64-linux-android --message-format=json |
    sed -n 's/.*"executable":"\([^"]*\)".*/\1/p')
cp target/aarch64-linux-android/release/scorert target/aarch64-linux-android/release/libscorert.so "$stage/"
cp "$tests" "$stage/scorert-tests"
# Blank lines get no reply, and the phone waits for one reply per line.
grep '[^[:space:]]' "$requests" > "$stage/requests.jsonl"
kotlinc=${KOTLINC:-kotlinc}
stdlib=${KOTLIN_STDLIB:-$(dirname "$(readlink -f "$(command -v "$kotlinc")")")/../lib/kotlin-stdlib.jar}
d8=$(ls "${ANDROID_HOME:?set ANDROID_HOME}"/build-tools/*/d8 | sort -V | tail -1)
"$kotlinc" bindings/android/smoke/Smoke.kt bindings/android/src/main/kotlin/com/safecircle/scorert/ScoreRT.kt \
    -d "$stage/smoke.jar"
"$d8" --min-api 24 --output "$stage" "$stage/smoke.jar" "$stdlib"

dir=/data/local/tmp/scorert
push="$stage/requests.jsonl=$dir/requests.jsonl"
for f in scorert scorert-tests libscorert.so classes.dex; do push="$push,$stage/$f=$dir/$f"; done
for f in tests/fixtures/*; do push="$push,$f=$dir/fixtures/${f##*/}"; done
for m; do
    name=${m##*/}
    push="$push,$m=$dir/models/$name"
    case $m in
        gs://*) replies=$out/host-$name.jsonl ;;
        *) replies=$stage/host-$name.jsonl && target/release/scorert "$m" < "$stage/requests.jsonl" > "$replies" ;;
    esac
    # A request without a good reply here would fail, or hang, on every phone, after the billing has started.
    [ "$(grep -c '"ok":true' "$replies")" = "$(grep -c . "$stage/requests.jsonl")" ] ||
        { echo "not every request has a good reply in $replies" >&2; exit 2; }
done

{ gcloud alpha device-run sessions submit android-executable \
    --device="$devices" \
    --executable=scripts/on-device.sh \
    --executable-args="$(echo "${SWEEP:-0}" | tr ' ' ,)" \
    --executable-timeout="${TIMEOUT:-25m}" \
    --other-files-to-push="$push" \
    --paths-to-pull=$dir/results.txt 2>&1 || echo $? > "$stage/status"; } | tee "$stage/log"

stored=$(sed -n 's|.*storage/browser/\([^]]*\)/\].*|\1|p' "$stage/log")
[ -n "$stored" ] || { echo "the session did not start" >&2; exit 1; }
session=${stored##*/}
results=$out/$session
mkdir "$results"
gcloud storage cp -r "gs://$stored/*" "$results/"
for f in "$out"/host-*.jsonl "$stage"/host-*.jsonl; do [ ! -f "$f" ] || cp "$f" "$results/"; done
echo "billed device time: $(gcloud beta device-run sessions describe "$session" --full \
    --format='value(sessionReport.billingReport.physicalDeviceDuration)')"
python3 "$root/scripts/devices_report.py" "$results" "$(echo "$devices" | tr , '\n' | grep -c .)"
[ ! -f "$stage/status" ] || exit "$(cat "$stage/status")"
