#!/system/bin/sh
# Runs on the phone (scripts/devices.sh puts it there): what the phone is, the parity tests, the Kotlin
# binding, then every model in models/ on requests.jsonl. Each argument is a thread count (0 picks the
# default) to time on the first 6 requests, before a run of all of them at the default.
# Everything goes to results.txt, which is pulled off the phone: Device Run does not keep the output.
cd /data/local/tmp/scorert || exit 1
chmod 755 scorert scorert-tests

# run MODEL THREADS REQUESTS: every reply, then the peak memory, read while the process is still alive.
run() {
    echo "== run model=$1 threads=$2 requests=$(grep -c . $3)"
    : > out
    rm -f peak
    { cat $3
      sleep 2
      while [ $(grep -c . out) -lt $(grep -c . $3) ] && pidof scorert > /dev/null; do sleep 1; done
      grep VmHWM /proc/$(pidof -s scorert)/status > peak; } | ./scorert models/$1 --threads $2 > out 2>&1
    cat out peak
    [ $(grep -c '"ok":true' out) -eq $(grep -c . $3) ] || echo "FAILED run $1 threads=$2"
}

report() {
    echo "== phone"
    for p in ro.product.model ro.build.version.sdk ro.soc.model ro.board.platform; do echo "$p=$(getprop $p)"; done
    echo "cores=$(grep -c '^processor' /proc/cpuinfo)"
    echo "capacity=$(cat /sys/devices/system/cpu/cpu[0-9]*/cpu_capacity 2>/dev/null | tr '\n' ' ')"
    grep -m1 '^Features' /proc/cpuinfo
    grep MemTotal /proc/meminfo

    echo "== tests"
    SCORERT_FIXTURES=$PWD/fixtures ./scorert-tests 2>&1 || echo "FAILED tests"

    echo "== kotlin"
    CLASSPATH=$PWD/classes.dex app_process -Djava.library.path=$PWD $PWD SmokeKt \
        $PWD/fixtures/tiny-gemma-q4.scorert 2>&1 || echo "FAILED kotlin"

    head -n 6 requests.jsonl > few.jsonl
    for model in $(ls models); do
        echo "== load $model"
        { time (echo '{"op":"info"}' | ./scorert models/$model); } 2>&1
        for threads in "$@"; do
            run $model $threads few.jsonl
        done
        run $model 0 requests.jsonl
    done
    echo "== done"
}

report "$@" > results.txt 2>&1
cat results.txt
! grep -q '^FAILED' results.txt && grep -q '^== done' results.txt
