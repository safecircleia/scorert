# ScoreRT design

ScoreRT is SafeCircle's on-device inference runtime. It runs two model families:

- **Gemma 3 1B** chat classifiers, such as Horizon Mobile: the model reads a chat window and one of a fixed set
  of answers is picked.
- **Vigil**: a ModernBERT (mmBERT) encoder with a small decision head that scores seven risk categories.

Priorities, in order: low RAM, precision, speed. CPU by default, with an opt-in [GPU backend](#gpu). No
network, no disk writes of chat data, no logging.

## Pass bars (written before measuring)

Engineering bars, measured on 2027-01-01 with the real checkpoints, which are not in this repository. The
tests in it use tiny random-weight models.

| Check | Bar | Result |
|---|---|---|
| Tokenizer | 100% token-id match with Hugging Face `tokenizers` on sampled chat prompts and edge cases, both vocabularies | Met: 0 differ on 29,633 Gemma prompts, 29,633 Vigil inputs and 69 edge cases |
| Architecture (tiny random models) | logits within 1e-4 of transformers / laya | Met: the tests assert it |
| Gemma, real weights, unquantized | decision-token logits within 1e-2 of transformers fp32 | Met: at most 1.3e-05 over 8 prompts of 331 to 804 tokens (2.6e-05 over the whole vocabulary), same top token every time |
| Vigil fp16 | same flags as the PyTorch reference, max probability difference below 1e-3 | Met: same flags on 100 inputs, difference at most 1.2e-07 |
| RAM | peak RSS below LiteRT-LM (Gemma) and TFLite (Vigil) | Met, see the [README](../README.md#performance) |
| Speed | warm verdict latency below them on the same machine and thread count | Gemma: met. Vigil: met at the median only (slower at the 90th percentile and on a full 512-token window) |

### GPU pass bars (written before measuring)

Measured on the test machine's integrated GPU (AMD Radeon, Vulkan) against the CPU path with `precise`, which
computes with the same f32 activations.

| Check | Bar | Result |
|---|---|---|
| Tiny random models | logits within 1e-4 of transformers / laya, as on the CPU | Met: the tests assert it |
| Gemma, real Q4 weights | decision-token logits within 1e-2 of the CPU; the same verdict on 500 sampled conversations | Met: at most 2.7e-05; the same verdict on all 500 |
| Vigil fp16 | same flags as the CPU on 100 inputs, max probability difference below 1e-3 | Met: same flags on all 100, difference at most 8.1e-07 |
| Speed | median warm verdict at least 1.5x faster than the CPU on 4 threads | Met: against `precise` 2.4x faster on Gemma and 1.9x on Vigil, against the default int8 mode 1.8x on both; on a desktop also running other work |
| Memory | peak resident plus GPU memory at most 200 MB above the CPU path | Met: 123 MiB more on Gemma and 82 MiB on Vigil, loading included |

## Choice decoding (Gemma)

A classifier that answers with one of a small set of strings does not need to generate them token by token. The
decision spec stored in the model file lists the allowed answers, the system prompt and how a chat window is cut.

1. Tokenize each choice on its own, without special tokens, and append the `<end_of_turn>` id. The sequences
   must be distinct and hold that id only at the end.
2. Build a token trie.
3. At a node with one child, take it without running the output layer. Consecutive forced tokens are fed as one
   batch.
4. At a branch, run the output layer for the children only, take the argmax, and report each child's softmax
   probability over the candidates.
5. Stop when a single choice remains.

The result equals greedy decoding whenever greedy would itself emit one of the choices. Candidate-only logits
mean the 262k-row output matrix is never scanned, so its pages stay on disk.

The prompt is `<bos><start_of_turn>user\n{system}\n\n{user}<end_of_turn>\n<start_of_turn>model\n`, where `user`
is the spec's `user_prefix` followed by the last `max_lines` lines, with surrounding whitespace stripped (the
Gemma chat template trims).

If the prompt does not fit `max_context`, the oldest tokens are dropped first. A long line is cut, not dropped
whole, so more of what was said is still read. A verdict computed from a NaN is an error, never a guess.

### Prefix reuse

The tokens up to and including the user prefix are fixed. Every call tokenizes the whole prompt and reuses the
cached keys and values only when it starts with that whole pinned prefix; otherwise it runs cold. After a verdict
only the pinned prefix stays cached and the rest is zeroed. A text stream that has not ended keeps its
conversation cached until it finishes, is stopped, or another request ends it. Closing the engine zeroes it all.

## Gemma 3 math (Gemma 3 1B IT)

- hidden 1152, layers 26, heads 4, kv heads 1, head_dim 256, intermediate 6912, vocab 262144
- embedding output is multiplied by sqrt(1152) = 33.94112549695428 (f32; a bf16 reference rounds it to 34.0)
- RMSNorm eps 1e-6; the checkpoint stores `w`, the scale applied is `1 + w`
- layer: `x += norm2(attn(norm1(x)))`, then `x += norm4(mlp(norm3(x)))`; `mlp = down(gelu_tanh(gate(x)) * up(x))`
- attention: q/k RMSNorm over head_dim, then RoPE; scale `256^-0.5 = 1/16`; causal; softmax in f32
- layer `i` is full attention when `(i + 1) % 6 == 0`, otherwise sliding: token `q` sees `k` when `k > q - 512`
- RoPE theta 1e6 for full layers, 10000 for sliding layers; `rotate_half` splits the head in two halves
- final RMSNorm; logits are `h · E^T` (tied embedding), no softcap
- stop ids: 1 (`<eos>`), 106 (`<end_of_turn>`); bos 2, `<start_of_turn>` 105
- LoRA merge: `W + (alpha / r) · B·A` in fp32, then quantize from fp32

## Vigil math

Encoder (ModernBERT, `jhu-clsp/mmBERT-base`):

- hidden 768, layers 22, heads 12 (head_dim 64), intermediate 1152, vocab 256000
- embeddings then LayerNorm; LayerNorm eps 1e-5 without bias; final LayerNorm
- layer: `x += Wo(attn(attn_norm(x)))` (layer 0 has no attn_norm), `x += mlp(mlp_norm(x))`
- `mlp(x) = Wo(gelu_erf(a) * b)` where `a, b = Wi(x).chunk(2)`: the activation is on the first half
- `Wqkv` is one matrix (2304 = q | k | v); attention scale `1/8`; bidirectional; RoPE theta 160000 everywhere
- layer `i` is full attention when `i % 3 == 0`, otherwise sliding: `|i - j| <= 64`

Decision head:

- `h += type_emb[qtype]` on every position
- two pre-norm `TransformerEncoderLayer`s (12 heads, feed-forward 3072, **ReLU**, LayerNorm eps 1e-5 with bias,
  linears with bias)
- scorer on the marker positions: `LayerNorm → Linear → gelu_erf → Linear(→1)`

Decision (follows the checkpoint's `vigil_spec.json`, not the 1024 in the agent config):

- two rows per conversation: `category` (8 markers) and `severity` (5 markers): `prefix_ids + tail of the state
  tokens + [sep]`, at most `seq_len` = 512; ScoreRT runs the true length instead of padding
- softmax per question with its temperature; category index 0 is benign
- gate `threshold` (or `argmax`) and per-category thresholds from the spec

## Tokenizers

Both are byte-fallback BPE with `" " → "▁"`:

- Gemma: no word splitting (the pre-tokenizer splits on spaces that no longer exist). Added tokens are matched
  first.
- mmBERT: Metaspace, prepend `▁` to each segment and split before each `▁`. Added tokens are matched first.

Merge order: lowest rank first, leftmost on ties. A character that is not in the vocabulary becomes its UTF-8
`<0xXX>` byte tokens if every byte has one, and `<unk>` otherwise (a run of those is one `<unk>`).

Chat text is encoded with control tokens disabled (`<bos>`, `<eos>`, `<start_of_turn>`, `<end_of_turn>` …), so
typed text cannot fake a turn end or separator. Other added tokens still match, as Hugging Face does.

## Model file

A `.scorert` file is a plain [safetensors](https://github.com/huggingface/safetensors) file:

- `__metadata__["scorert"]`: JSON with format version, architecture, config, tokenizer settings, decision spec.
- Tensor names are canonical (`layers.{i}.q`, ...). Quantized tensors add a `.scale` tensor:
  - `Q8`: dtype I8 `[rows, cols]`, scale F32 `[rows]`
  - `Q4`: dtype U8 `[rows, cols/2]`, scale F16 `[rows, cols/32]`; ggml `Q4_0` nibble layout: byte `j` of a
    32-value block holds element `j` (low nibble) and element `j + 16` (high nibble), value `(nibble - 8) · scale`
- Tokenizer tables are sorted so lookups are binary searches in the mapped file (no hash maps in RAM).
- The embedding table is written last.

The loader checks every shape, dtype and size against the architecture with checked arithmetic before building
any slice.

## Precision rules

- Weights are read straight from the mapped file in one layout for all CPUs; nothing is repacked into RAM. The GPU
  backend keeps one copy of the layer weights in GPU memory, in the same layout.
- f32 accumulation in the kernels and f32 softmax for the choice; the Vigil decision softmax is f64, as in the
  reference. Results do not depend on the thread count: each output value is computed by one thread.
- Activations: dynamic int8 per 32-value block for the integer kernels, or `precise` mode (f32 activations,
  dequantized weights).
- Vigil stays fp16, as published (lossless).

## Threads

Phones mix fast and slow cores, and Android moves threads between them. Two rules came out of timing on physical
phones (`scripts/devices.sh`):

- A request runs inside the thread pool. Handing each matrix product to the pool from the caller's thread put the
  caller and the workers to sleep between products, and on a phone with two fast cores two threads were then slower
  than one.
- Products are split into many small chunks, each a job of its own, so that a slow core holds up the rest by one
  small chunk at most.

The default stays at four threads: eight were faster on most phones tried and slower on one, and cost more CPU
time.

## GPU

Built with the `gpu` cargo feature and turned on per engine with the option `gpu`. Compute shaders run through
[wgpu](https://github.com/gfx-rs/wgpu): Vulkan on Android and Linux, Metal on iOS and macOS. Not in the browser yet.

- **What runs there.** The transformer layers of both models, for every forward of two tokens or more. Single-token
  steps of text generation, the embedding lookup, the final norm, the output rows and Vigil's decision head stay on
  the CPU.
- **Numbers.** Activations are f32, as in `precise` mode. Q4 (Gemma) and fp16 (Vigil) weights are read by the
  shaders as stored in the file. The shaders carry the CPU's approximations of exp, tanh and erf, and the RoPE sines
  and cosines are computed on the CPU and uploaded, because shading languages bound their precision loosely.
- **Matrix products** are where the time goes. Each invocation takes 8, 16 or 32 inputs of a row, more for larger
  matrices with more inputs. A matrix with few rows also splits each row's columns across workgroups and adds the
  partial sums in a second pass: without that, the test GPU ran short, wide matrices several times slower than tall
  ones on short inputs.
- **Self-check.** When the model is opened, fixed inputs run on the CPU and then on the GPU; if the results differ,
  the GPU is not used. Between them the inputs reach every matrix product kernel a request can.
- **Memory.** The weights are copied to GPU memory once, layer by layer, and each layer's mapped pages are released
  as it goes, so that the two copies are not both in memory. Work is submitted a layer at a time, with at most one
  more waiting. The CPU's key/value cache stays the only lasting one: the GPU holds a copy for one request.
- **Falling back.** A model or machine the backend cannot run (no adapter, a software adapter, other weight types),
  a driver error, a lost device, 30 seconds without an answer or an output that is not a number or all zeros turns
  the GPU off for that engine. The request is finished on the CPU, the GPU's copy of the weights is freed, and
  `info` says why. Size is not a failure: a conversation too long for the device's buffers or dispatches runs on the
  CPU and the GPU stays on. A Vigil model whose longest input would not fit is never put on the GPU.
- **Privacy.** Every GPU buffer that held activations, keys or values is zeroed when its request ends; once a GPU
  has failed, that cannot be guaranteed. Copies that wgpu and the graphics driver make in flight are out of
  ScoreRT's reach.
- **Tuned on one GPU.** The kernel choices were measured on an AMD integrated GPU. Phone GPUs may want others.

## Platforms

- One Rust crate. Core has no C/C++ dependencies.
- API: one JSON-in, JSON-out call, wrapped as a C ABI, Kotlin/JNI, Swift and wasm.
- Android: `arm64-v8a` (and x86_64 for emulators), `-z max-page-size=16384`.
- iOS: static library; building the XCFramework needs a Mac.
- Web: wasm `simd128`, single-threaded.
