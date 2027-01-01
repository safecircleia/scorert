<div align="center">

<h1><img src="docs/brand/banner.svg" alt="ScoreRT"></h1>

**A small on-device inference runtime, written in Rust.**<br>
Runs Gemma 3 chat classifiers and the Vigil risk classifier on the CPU, for Android, iOS and the web, with an
optional GPU backend.

[Quick start](#quick-start) · [Performance](#performance) · [GPU](#gpu) · [Platforms](#platforms) · [Design](docs/design.md) · [Limits](#limits)

![Status: alpha](https://img.shields.io/badge/status-alpha-ff4b1f)
![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B-111318)
![Platforms: Android, iOS, Web](https://img.shields.io/badge/platforms-Android%20%C2%B7%20iOS%20%C2%B7%20Web-111318)
![Runs on the device](https://img.shields.io/badge/inference-on--device-111318)
![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-111318)

</div>

> [!WARNING]
> **ScoreRT is alpha software.** The API and the model file format can change without notice. No app uses it
> yet, on iOS it has run only in a simulator, and it should not be used to make safety decisions.

## Why

- **Low memory.** Weights are read straight from the mapped model file. After a verdict, a Gemma 3 1B model
  holds about 15 MiB of anonymous memory.
- **Fast verdicts.** For Gemma, the system prompt is computed once and a closed set of answers is scored
  instead of generated: the output layer runs only where the answers differ, and each of those choices comes
  with a probability.
- **Private.** No network calls, no files written, no logging. A conversation's cached keys and values are
  zeroed when its verdict or text stream ends.
- **Small.** The Android library is about 1 MiB and the wasm file 0.4 MiB.

## Quick start

Needs Rust 1.89 or later.

```sh
git clone https://github.com/safecircleia/scorert
cd scorert
cargo build --release

echo '{"op":"classify","messages":["a: hello","b: the cat on the mat"]}' \
  | ./target/release/scorert tests/fixtures/tiny-gemma-q4.scorert
```

That test model has random weights, so its answer means nothing; it shows the request and response format.

## Convert a model

```sh
# Gemma 3 1B, with an optional LoRA adapter and your own decision spec
python3 python/convert.py gemma3 --base gemma-3-1b-it --adapter my-adapter \
    --decision python/specs/example.json --name my-classifier --out my-classifier.scorert

# Vigil (https://github.com/safecircleia/vigil)
python3 python/convert.py vigil --model vigil-checkpoint --name vigil --out vigil.scorert
```

Only numpy is needed. The directories must look like this:

- Gemma: `--base` holds `config.json`, one `model.safetensors` and `tokenizer.json`; `--adapter` is a PEFT
  LoRA folder.
- Vigil: `--model` holds `model.safetensors`, `encoder/config.json`, `tokenizer/tokenizer.json` and
  `litert/vigil_spec.json`.

A decision spec holds the system prompt, the allowed answers and how many of the latest messages to read; see
[python/specs/example.json](python/specs/example.json). Converted Gemma weights stay under the
[Gemma Terms](https://ai.google.dev/gemma/terms) ([licensing notes](docs/research.md#licensing)).

## API

One JSON request in, one JSON response out. The command line reads one request per line.

| Request | What it does |
|---|---|
| `{"op":"classify","messages":[…]}` or `{"op":"classify","text":"…"}` | Gemma: `answer`, its `probability`, and `scores` (see below). Vigil: `flags`, `scores`, `benign`, `severity` |
| `{"op":"generate","user":"…","system":"…","max_tokens":128}` | Greedy text generation (Gemma); add `"stream":true`. `system` is trusted text |
| `{"op":"generate","prompt":"…"}` | The same from a raw prompt, control tokens included: trusted text only |
| `{"op":"next","stream":1}` | The next piece of the stream that `generate` returned |
| `{"op":"stop","stream":1}` | Ends that stream and drops its text |
| `{"op":"info"}` | Model, thread count, kernels and backend in use |
| `{"op":"tokenize","text":"…"}`, `{"op":"score","ids":[…],"candidates":[…]}` | For tooling and parity checks |

A failed request answers `{"ok":false,"error":"…"}`. `classify`, `generate` and `score` end an open stream.

**Gemma `scores`.** The answer is chosen one branch at a time. Where a branch separates the values of an answer
field cleanly, `scores` gives the probability of each value at that branch, given what was already chosen. Other
fields are left out.

**Options** are set when a model is opened, not per request: as flags on the command line (`--threads`,
`--precise`, `--max-context`, `--gpu`) or as the options argument of the bindings, for example
`{"threads": 2, "precise": false, "max_context": 4096}`.

| Option | Meaning |
|---|---|
| `threads` | Default: up to four. Some phones are faster with more, some slower: see [Performance](#performance) |
| `precise` | f32 activations instead of int8 |
| `max_context` | Gemma only, in tokens. Default 4096, at most 32,768 |
| `gpu` | Run the models on the graphics chip, in a build with the `gpu` feature ([GPU](#gpu)). Off by default |

**Long chats.** A Gemma decision spec says how many of the latest messages are read (`max_lines`); older ones
are left out, and the reply does not say so. If those messages still do not fit `max_context`, the oldest tokens
are dropped and the reply says `truncated`. Vigil reads the newest tokens that fit its 512-token window and
reports `truncated` the same way.

## Platforms

| Platform | How |
|---|---|
| Android 7+ (arm64-v8a, x86_64) | `rustup target add aarch64-linux-android x86_64-linux-android`, then `ANDROID_NDK_HOME=… bindings/android/build.sh`, then `ScoreRT.open(path).use { it.run(request) }` from Kotlin. `bindings/android/smoke.sh MODEL` runs it on a device or emulator and also needs `ANDROID_HOME`, `adb` and `kotlinc`. `build.sh --features gpu` adds the [GPU backend](#gpu). |
| iOS 15+ | On a Mac with Xcode: `rustup target add aarch64-apple-ios aarch64-apple-ios-sim x86_64-apple-ios`, then `bindings/ios/build-xcframework.sh`, then add the Swift package. |
| Web | `bindings/web/build.sh` (needs wasm-pack), then `load(await fetch(url))` inside a Web Worker. Serve the model uncompressed, with `Content-Length`. Single thread; the whole model sits in wasm memory, which a phone browser may refuse. |
| C | [include/scorert.h](include/scorert.h) |

**Releases.** A tag `vX.Y.Z` publishes a pre-release with an archive for each platform above, and the command line
and C library for Linux (x86_64 and arm64, glibc 2.39 or newer) and macOS (Apple silicon). Each comes with a
SHA-256 sum and signed build provenance: `gh attestation verify FILE --repo safecircleia/scorert`. Release builds
are CPU only. No release has been published yet.

## Performance

Measured on 2027-01-01 on a desktop Ryzen 7 7730U with four threads, **not on a phone** (phone timings are
further down), on the CPU on both sides, over 30 held-out synthetic chats. The references are Google's
[LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) 0.21.0 (greedy, a new conversation per check) and
Vigil's TFLite fp32 file with [LiteRT](https://github.com/google-ai-edge/LiteRT) 2.4.1.

**Gemma 3 1B classifier** (Horizon Mobile)

| | ScoreRT q4 | LiteRT-LM int4 | LiteRT-LM int8 |
|---|---|---|---|
| Model file | 676 MiB | 568 MiB | 1,001 MiB |
| Verdict: median / 90th percentile | 1.5 / 2.4 s | 4.2 / 5.2 s | 3.9 / 4.6 s |
| First verdict after loading | 5.5 s | 7.6 s | 5.6 s |
| Load | under 0.1 s | 2 s (4 s the first time) | 1 s (1.6 s the first time) |
| Peak memory (resident) | 470 MiB | 1,305 MiB | 1,711 MiB |
| Cache written next to the model | none | 542 MiB | 962 MiB |

Per token ScoreRT is no faster (103 prompt tokens per second against 107 and 131). It is quicker per verdict
because it computes the system prompt once and scores the allowed answers instead of generating them.
LiteRT-LM's memory includes its Python host (47 MiB).

**Vigil**

| | ScoreRT fp16 | TFLite fp32 |
|---|---|---|
| Model file | 626 MiB | 1,229 MiB |
| Verdict: median / 90th percentile | 1.2 / 1.8 s | 1.5 / 1.6 s |
| Peak memory (resident) | 326 MiB | 1,143 MiB |

Flags matched TFLite on every chat tested, with probabilities within 0.000005. ScoreRT's time grows with the
conversation and the TFLite file's does not: a full 512-token window takes about 3.0 s in ScoreRT and 1.4 s in
TFLite.

**Android phones** (ScoreRT alone, default threads, the same 30 chats). One run per phone on 2027-01-01, on
physical phones rented from Google's Developer Device Platform, with the model file already in the file cache.
Times are per verdict, median / 90th percentile; the first one also computes the system prompt.

| Phone | Chip | Gemma q4 | Gemma first verdict | Vigil |
|---|---|---|---|---|
| Galaxy S25, Android 16 | Snapdragon 8 Elite | 1.5 / 2.1 s | 3.8 s | 1.8 / 2.1 s |
| Pixel 10, Android 16 | Tensor G5 | 2.0 / 3.1 s | 8.0 s | 1.9 / 2.6 s |
| Pixel 6, Android 13 | Tensor | 2.7 / 4.2 s | 9.0 s | 2.9 / 3.9 s |
| Pixel 5, Android 11 | Snapdragon 765G | 4.9 / 7.6 s | 17 s | 5.4 / 7.8 s |
| Galaxy A15 5G, Android 16 | Dimensity 6100+ | 5.1 / 7.8 s | 18 s | 5.5 / 8.1 s |
| Moto G05, Android 15 | Helio G81 | 8.9 / 14 s | 30 s | 10 / 15 s |

An older Fujitsu F-01L (Android 8.1, no dot-product instructions), on the first ten of those chats, took 14 s
per Gemma verdict at the median (57 s for the first) and 17 s per Vigil verdict. Every phone made the same
decisions as the desktop on every chat it ran, and passed the parity tests and a check of the Kotlin binding.
Peak resident memory was at most 480 MiB for Gemma and 330 MiB for Vigil.

Eight threads (`{"threads": 8}`), compared with the default on five of the chats, took 0.6 to 0.9 times as long
per Gemma verdict on six of the seven phones and 1.45 times as long on the Pixel 10; for Vigil the range was 0.6
to 1.1. They used up to 1.4 times the CPU time where that was measured, so try it on your own phones first.

**Web** (headless Chrome, one thread, Gemma q4, a two-line chat): load 1.6 s over localhost (0.65 s from a copy
in OPFS), first verdict 18 s, later ones about 2.7 s, 698 MiB of wasm memory.

**Code size:** LiteRT-LM 0.21.0 adds 21.8 MiB (arm64) and 27.9 MiB (x86_64) of native libraries to an Android
release build; ScoreRT's library is 1.0 and 1.2 MiB.

## GPU

A build with the `gpu` cargo feature, opened with the option `gpu` (`--gpu` on the command line), runs the
transformer layers on the graphics chip through [wgpu](https://github.com/gfx-rs/wgpu): Vulkan on Android and Linux,
Metal on iOS and macOS. It is off by default. When a model is opened, fixed inputs run on the CPU and then on the
GPU. If there is no GPU, or it disagrees, fails or stops answering, the work is done on the CPU and `info` says why.

```sh
cargo build --release --features gpu
./target/release/scorert MODEL --gpu
```

Measured on 2027-01-01 on the integrated GPU of the same desktop (AMD Radeon, Vulkan), over the 30 chats above,
three rounds of each in turn; the CPU columns use four threads. Other programs were running, so the CPU figures are
a little slower than in [Performance](#performance) and all of them are rough: in the busiest round Vigil ran about
as fast on the CPU as on the GPU.

| Gemma 3 1B q4 | GPU | CPU | CPU, `precise` |
|---|---|---|---|
| Verdict: median / 90th percentile | 0.9 / 1.5 s | 1.7 / 2.6 s | 2.2 / 3.4 s |
| First verdict after loading | 3.0 s | 5.5 s | 7.5 s |
| Load | 2.1 s | under 0.1 s | under 0.1 s |
| Peak memory, resident plus GPU | 596 MiB | 474 MiB | 473 MiB |

| Vigil fp16 | GPU | CPU | CPU, `precise` |
|---|---|---|---|
| Verdict: median / 90th percentile | 0.7 / 1.4 s | 1.3 / 1.8 s | 1.4 / 2.1 s |
| Load | 0.7 s | under 0.1 s | under 0.1 s |
| Peak memory, resident plus GPU | 410 MiB | 328 MiB | 328 MiB |

Against the CPU with `precise`, on the real checkpoints, Gemma gave the same answer on all 500 sampled conversations
and Vigil the same flags on all 100 inputs.

- It has never run on a phone's GPU, Metal has run only on a Mac in CI, and the kernels are tuned on one AMD chip.
- The Android library grows from 1.0 to 4.5 MiB (arm64) and from 1.2 to 5.1 MiB (x86_64). The Swift package does not
  build it yet.
- No browser (WebGPU) yet.

## Limits

- CPU by default. The [GPU backend](#gpu) is new and has not run on a phone. No NPU or TPU.
- Two model families: Gemma 3 text, and ModernBERT with Vigil's head. It is not a general runtime.
- No 32-bit Arm.
- Run so far on an x86_64 Linux desktop, headless Chrome on it, an x86_64 Android emulator, seven arm64 Android
  phones and, in CI, Arm Linux, Apple silicon Macs and the iOS simulator.
- x86 without AVX2, such as that emulator, falls back to scalar code and is several times slower than
  LiteRT-LM (a first verdict took 33 s against 9 s; thread counts were not matched).
- No i8mm kernels yet.
- On iOS it has run only in the simulator, in CI: the Swift package loads the test model and classifies.

## Development

```sh
cargo test --release
cargo test --release --target aarch64-unknown-linux-musl               # NEON kernels under QEMU
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER='qemu-aarch64 -cpu cortex-a53' \
    cargo test --release --target aarch64-unknown-linux-musl           # the same without dot product
cargo test --release --target wasm32-wasip1 --no-default-features      # wasm kernels under Node
```

`python/make_fixtures.py` builds the tiny test models, and `python/check_parity.py` compares a converted model
with the reference implementations. Both need more than numpy (PyTorch, transformers, and for
Vigil the `laya` package); their first lines say what. [docs/design.md](docs/design.md) explains how the pieces work and what they
had to pass.

**Physical phones.** `scripts/devices.sh OUT_DIR redfin-30,pa1q-36 requests.jsonl model.scorert` runs the tests,
the Kotlin binding and timed requests on phones rented through Google's
[Developer Device Platform](https://cloud.google.com/products/developer-device-platform), and fails if a phone
decides differently from this machine. It bills your Google Cloud project per device-minute; the first lines of
the script list what else it needs.

Contributions follow the [SafeCircle contributing guide](https://github.com/safecircleia/.github/blob/main/CONTRIBUTING.md).

## Licence

ScoreRT is released under the [Apache License 2.0](LICENSE); see [NOTICE](NOTICE). The licence does not cover
the ScoreRT and SafeCircle names and logos, including the artwork in [docs/brand](docs/brand/README.md). Model
weights are not part of this repository and have their own terms.
