# Research notes (January 2027)

What was read before and while designing ScoreRT. Sources: web search, arXiv, OpenAlex, Semantic
Scholar, vendor documentation and source code. **Google Scholar refused every scripted request (HTTP
429), so nothing here comes from it**, and Semantic Scholar refused half of its queries.

**checked** means a second pass re-read the claim at its source. **reported** means it was read once or
only seen as a search summary: read the source before quoting it.

## What shaped the design

| Finding | Source | Used for |
|---|---|---|
| Gemma 3 1B weights: bf16 2.0 GB, int4 0.5 GB, int4 block-32 0.7 GB, SFP8 1.0 GB (checked) | [Gemma 3 report](https://arxiv.org/pdf/2503.19786), table 3 | int4 block-32 weights |
| ggml's `Q4_0` block keeps element `j` in the low nibble and `j+16` in the high one; an Arm article saying even/odd is wrong (checked) | [ggml-quants.c](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-quants.c) | file layout |
| int4 × int8 products cannot saturate `maddubs`; int8 × int8 can, so activations are clamped to ±127 (reported) | [llama.cpp x86 kernels](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cpu/arch/x86/quants.c) | AVX2 kernels |
| Asymmetry buys little for weights and much more for activations (reported) | [arXiv 2507.17417](https://arxiv.org/html/2507.17417v3) | symmetric per-block int4 |
| A fixed prompt prefix can be computed once and reused; it speeds prefill only (reported) | [SGLang](https://arxiv.org/pdf/2312.07104) | pinned prefix cache |
| Grammar engines (XGrammar, llguidance) earn their cost on large schemas (reported) | [XGrammar](https://arxiv.org/abs/2411.15100), [llguidance](https://github.com/guidance-ai/llguidance) | a trie over the fixed answers instead |
| A compressed safety classifier can keep its pooled F1 while losing accuracy that matters, and export or tokenizer bugs can be the cause (reported) | [Semantic Scholar](https://www.semanticscholar.org/paper/8052f4415cd4a192598d9087cf9a4102f49e563a) | exact tokenizer parity |
| A llama.cpp file-parser overflow fix was bypassed through a second multiplication (checked) | [GHSA-3p4r-fq3f-q74v](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-3p4r-fq3f-q74v) | every size checked in the loader |
| `torch.load` has had code-execution bugs even with `weights_only=True` (reported) | [CVE-2025-32434](https://osv.dev/CVE-2025-32434) | safetensors only, no pickle |
| 16 KB pages on Android: builds outside CMake/ndk-build pass `-Wl,-z,max-page-size=16384` themselves (checked) | [page sizes](https://developer.android.com/guide/practices/page-sizes) | `.cargo/config.toml` |
| Browser threads need COOP/COEP headers; memory64 is not in Safari; mobile tabs have far less than wasm32's 4 GB (reported) | [web.dev](https://web.dev/articles/why-coop-coep), [caniuse](https://caniuse.com/wf-wasm-memory64) | single-threaded wasm first |
| iOS static libraries and XCFrameworks need Apple's SDK and `xcodebuild` (reported) | [Rust platform support](https://doc.rust-lang.org/beta/rustc/platform-support/apple-ios.html) | iOS is built on a Mac |

## Runtimes surveyed

| Runtime | Note |
|---|---|
| [LiteRT-LM](https://developers.google.com/edge/litert-lm/overview.md) | Google's on-device LLM runtime; the baseline here. Constrained decoding is documented for tool use only |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | General GGUF engine with grammars; ModernBERT support is recent |
| [MLC-LLM / WebLLM](https://github.com/mlc-ai/mlc-llm) | GPU-centric compiler stack; no CPU-only phone path |
| [wllama](https://github.com/ngxson/wllama) | llama.cpp in the browser; 4 GB per instance, threads need COOP/COEP |
| [mistral.rs](https://github.com/EricLBuehler/mistral.rs) | Rust, desktop: no Android, iOS or wasm target listed |
| [Cactus](https://github.com/cactus-compute/cactus) | C++ mobile engine; its speed and RAM figures are the vendor's own |
| [mllm](https://github.com/UbiquitousLearning/mllm) | C++ mobile engine with int4 Arm kernels |
| [MediaPipe LLM Inference](https://developers.google.com/edge/mediapipe/solutions/genai/llm_inference/index) | Deprecated in favour of LiteRT-LM |
| [ExecuTorch](https://docs.pytorch.org/executorch/1.6/llm/export-llm-optimum.html) | No Gemma export recipe in the docs read |
| [candle](https://github.com/huggingface/candle) | Rust, has ModernBERT; a general tensor library |

None of the general engines documents both of ScoreRT's models with a fixed-answer verdict path.

## Looked at and left out

- **KV cache quantization** ([KIVI](https://arxiv.org/abs/2402.02750), KVQuant): for long contexts and
  large batches.
- **Flash offload** ([LLM in a flash](https://arxiv.org/abs/2312.11514),
  [PowerInfer-2](https://arxiv.org/abs/2406.06282)): for models larger than RAM.
- **Speculative decoding** ([LLMCad](https://arxiv.org/abs/2309.04255)): a verdict needs two logit
  evaluations, so there is nothing to speculate.
- **Lookup-table kernels** ([T-MAC](https://arxiv.org/abs/2407.00088), Vec-LUT): up to 4× claimed over
  llama.cpp; unmeasured here and precision not covered. The next thing to try on Arm.
- **Repacking weights at load** (llama.cpp
  [repack.h](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cpu/repack.h)):
  faster kernels, but a private copy of the weights in RAM instead of pages mapped from the file.
- **i8mm**: the often-quoted 1.88× from llama.cpp
  [PR #17494](https://github.com/ggml-org/llama.cpp/pull/17494) was measured with i8mm disabled, on the
  dot-product path (checked). ScoreRT uses dot-product; i8mm still needs its own measurement.
- **Relaxed SIMD** on the web: uneven browser support and implementation-defined rounding.

## Licensing

Gemma 3 weights are under the [Gemma Terms](https://ai.google.dev/gemma/terms): anyone distributing a
derivative (a converted, fine-tuned model) must pass on the use restrictions and a copy of the terms,
ship a `Notice` file and mark modified files (checked). Gemma 4 is published under Apache 2.0 instead
([announcement](https://opensource.googleblog.com/2026/03/gemma-4-expanding-the-gemmaverse-with-apache-20.html),
checked; the licence text was not read).

## Gaps

- LiteRT-LM's published Gemma 3 1B speed and memory table sits on a gated model card and could not be
  read, so ScoreRT's comparison is measured locally instead.
- No phone measurement of any runtime was done here, and no primary source for the RAM use of the other
  engines on phones was found.
- Apple does not document whether clean mapped file pages count towards an iOS app's memory limit.
