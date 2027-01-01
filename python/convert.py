#!/usr/bin/env python3
"""Convert Hugging Face checkpoints into ScoreRT's single-file model format.

    convert.py gemma3 --base DIR [--adapter DIR] --decision specs/example.json --out gemma.scorert
    convert.py vigil --model DIR --out vigil.scorert

The output is a plain safetensors file (docs/design.md). Only numpy is needed.
"""
from __future__ import annotations

import argparse
import atexit
import json
import struct
import sys
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
ITEM_SIZE = {"F32": 4, "U32": 4, "F16": 2, "BF16": 2, "I8": 1, "U8": 1}
NUMPY = {"F32": np.float32, "U32": np.uint32, "F16": np.float16, "I8": np.int8, "U8": np.uint8}
GEMMA_NOTICE = "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms"
# added_token flags, matching src/tokenizer.rs
SPECIAL, LSTRIP, RSTRIP = 1, 2, 4
NO_TOKEN = 0xFFFFFFFF


def fail(message: str) -> None:
    sys.exit(f"convert.py: {message}")


class Checkpoint:
    """Read-only view of one safetensors file; tensors come back as float32."""

    def __init__(self, path: Path):
        if not path.is_file():
            fail(f"missing {path} (sharded checkpoints are not supported)")
        with path.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            if n > 100_000_000:
                fail(f"{path}: header too large")
            self.header = json.loads(f.read(n))
        self.header.pop("__metadata__", None)
        self.data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)

    def __contains__(self, name: str) -> bool:
        return name in self.header

    def shape(self, name: str) -> tuple:
        if name not in self.header:
            fail(f"checkpoint has no tensor {name!r}")
        return tuple(self.header[name]["shape"])

    def f32(self, name: str, rows: slice | None = None) -> np.ndarray:
        shape = self.shape(name)
        info = self.header[name]
        begin, end = info["data_offsets"]
        dtype = info["dtype"]
        if rows is not None:
            row = int(np.prod(shape[1:])) * ITEM_SIZE[dtype]
            begin, end = begin + rows.start * row, begin + min(rows.stop, shape[0]) * row
            shape = (min(rows.stop, shape[0]) - rows.start, *shape[1:])
        raw = np.asarray(self.data[begin:end])
        if dtype == "BF16":
            out = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dtype in ("F16", "F32"):
            out = raw.view(NUMPY[dtype]).astype(np.float32)
        else:
            fail(f"{name}: unsupported dtype {dtype}")
        return out.reshape(shape)


def quant_q8(w: np.ndarray) -> tuple:
    """Per-row symmetric int8: w[r] ~= q[r] * scale[r]."""
    amax = np.abs(w).max(axis=1)
    scale = (amax / 127).astype(np.float32)
    inv = np.divide(1.0, scale, out=np.zeros_like(scale), where=scale > 0)
    q = np.clip(np.rint(w * inv[:, None]), -127, 127).astype(np.int8)
    return q, scale


def quant_q4(w: np.ndarray) -> tuple:
    """32-value blocks, ggml Q4_0 layout: value = (nibble - 8) * scale, element j low, j+16 high.

    Follows ggml's quantize_row_q4_0_ref (MIT; see NOTICE).
    """
    rows, cols = w.shape
    if cols % 32:
        fail(f"q4 needs a multiple of 32 columns, got {cols}")
    b = w.reshape(rows, cols // 32, 32)
    extreme = np.take_along_axis(b, np.abs(b).argmax(axis=2)[..., None], axis=2)[..., 0]
    # The extreme value maps to -8, so the scale carries its sign. Quantize with the stored (f16) scale.
    scale = (extreme / -8).astype(np.float16)
    wide = scale.astype(np.float32)
    inv = np.divide(1.0, wide, out=np.zeros_like(wide), where=wide != 0)
    q = np.clip(np.floor(b * inv[..., None] + 8.5), 0, 15).astype(np.uint8)
    data = q[..., :16] | (q[..., 16:] << 4)
    return data.reshape(rows, cols // 2), scale


class Writer:
    """Streams tensors into a safetensors file whose layout is fixed before any data is produced.

    4-byte tensors come first, then 2-byte, then 1-byte, so every tensor stays aligned with no padding.
    """

    def __init__(self):
        self.declared: dict = {}

    def declare(self, name: str, dtype: str, shape: tuple) -> None:
        if name in self.declared:
            fail(f"tensor {name} declared twice")
        self.declared[name] = (dtype, tuple(int(d) for d in shape))

    def declare_weight(self, name: str, kind: str, shape: tuple) -> None:
        rows, cols = shape
        if kind == "q4":
            self.declare(name, "U8", (rows, cols // 2))
            self.declare(f"{name}.scale", "F16", (rows, cols // 32))
        elif kind == "q8":
            self.declare(name, "I8", (rows, cols))
            self.declare(f"{name}.scale", "F32", (rows,))
        else:
            self.declare(name, kind.upper(), shape)

    def open(self, path: Path, metadata: dict) -> None:
        offset, header = 0, {"__metadata__": {"scorert": json.dumps(metadata, ensure_ascii=False)}}
        self.offsets = {}
        for name, (dtype, shape) in sorted(self.declared.items(), key=lambda kv: -ITEM_SIZE[kv[1][0]]):
            size = ITEM_SIZE[dtype] * int(np.prod(shape))
            header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
            self.offsets[name] = (offset, size)
            offset += size
        encoded = json.dumps(header, ensure_ascii=False).encode()
        encoded += b" " * (-(8 + len(encoded)) % 64)
        # Written beside the target and renamed when complete, so a failed run leaves no model file.
        self.path, self.partial = path, path.with_name(path.name + ".partial")
        atexit.register(self.partial.unlink, missing_ok=True)
        self.file = self.partial.open("wb")
        self.file.write(struct.pack("<Q", len(encoded)) + encoded)
        self.start = 8 + len(encoded)
        self.file.truncate(self.start + offset)
        self.missing = {name: size for name, (_, size) in self.offsets.items()}

    def put(self, name: str, array: np.ndarray, row: int = 0) -> None:
        """Writes `array` at first-dimension index `row` of tensor `name`."""
        dtype, shape = self.declared[name]
        offset, size = self.offsets[name]
        array = np.ascontiguousarray(array, dtype=NUMPY[dtype])
        # A broken checkpoint, or a value too large for float16, must not reach a model file.
        if array.dtype.kind == "f" and not np.isfinite(array).all():
            fail(f"{name}: values that are not finite")
        if array.shape[1:] != shape[1:]:
            fail(f"{name}: shape {array.shape} does not fit {shape}")
        stride = size // shape[0] if shape[0] else 0
        if row * stride + array.nbytes > size:
            fail(f"{name}: write past the end")
        self.file.seek(self.start + offset + row * stride)
        self.file.write(array.tobytes())
        self.missing[name] -= array.nbytes

    def put_weight(self, name: str, kind: str, w: np.ndarray, row: int = 0) -> None:
        if kind == "q4":
            data, scale = quant_q4(w)
        elif kind == "q8":
            data, scale = quant_q8(w)
        else:
            self.put(name, w, row)
            return
        self.put(name, data, row)
        self.put(f"{name}.scale", scale, row)

    def close(self) -> None:
        unwritten = [name for name, size in self.missing.items() if size]
        if unwritten:
            fail(f"tensors not fully written: {unwritten[:5]}")
        self.file.close()
        self.partial.replace(self.path)


def require_control_tokens(path: Path, names: tuple) -> None:
    """The runtime keeps typed text from becoming a control token only if the tokenizer marks it special."""
    added = {t["content"]: t for t in json.loads(path.read_text(encoding="utf-8"))["added_tokens"]}
    unprotected = [n for n in names if not added.get(n, {}).get("special")]
    if unprotected:
        fail(f"{path}: control tokens that are not marked special: {unprotected}")


def tokenizer_tables(path: Path, model_vocab: int) -> tuple:
    """Byte-fallback BPE from a tokenizer.json, as sorted tables the runtime can search in place."""
    spec = json.loads(path.read_text(encoding="utf-8"))
    model = spec["model"]
    if model["type"] != "BPE" or not model.get("byte_fallback"):
        fail("only byte-fallback BPE tokenizers are supported")
    if model.get("continuing_subword_prefix") or model.get("end_of_word_suffix"):
        fail("subword prefixes and suffixes are not supported")
    norm = spec["normalizer"]
    if not (norm and norm["type"] == "Replace" and norm["pattern"] == {"String": " "} and norm["content"] == "▁"):
        fail(f"unsupported normalizer: {norm}")
    pre = spec["pre_tokenizer"]
    if pre["type"] == "Split" and pre["pattern"] == {"String": " "}:
        metaspace = False  # splits on spaces that the normalizer already removed
    elif pre == {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True}:
        metaspace = True
    else:
        fail(f"unsupported pre_tokenizer: {pre}")

    vocab = model["vocab"]
    strings = [b""] * model_vocab
    for token, i in vocab.items():
        if i < model_vocab:
            strings[i] = token.encode()
    added = []
    for token in spec["added_tokens"]:
        if token["id"] >= model_vocab:
            continue  # e.g. Gemma's image placeholder, which the text model cannot embed
        if token.get("normalized") or token.get("single_word"):
            fail(f"unsupported added token {token['content']!r}")
        strings[token["id"]] = token["content"].encode()
        flags = SPECIAL * token["special"] | LSTRIP * token["lstrip"] | RSTRIP * token["rstrip"]
        added.append((token["content"].encode(), token["id"], flags))
    added.sort()

    special_ids = {i for _, i, flags in added if flags & SPECIAL}
    merges = []
    for rank, pair in enumerate(model["merges"]):
        left, right = pair.split(" ") if isinstance(pair, str) else pair
        merged = vocab[left + right]
        if merged in special_ids:
            fail(f"merge {rank} would produce a control token")
        merges.append((vocab[left], vocab[right], rank, merged))
    merges.sort()
    if any(a[:2] == b[:2] for a, b in zip(merges, merges[1:])):
        fail("duplicate merge pair")

    byte_ids = [vocab.get(f"<0x{b:02X}>", NO_TOKEN) for b in range(256)]  # mmBERT has no <0x09>
    offsets = np.cumsum([0] + [len(s) for s in strings], dtype=np.uint64)
    order = sorted((s, i) for i, s in enumerate(strings) if s)
    tables = {
        "tok.str_offsets": ("U32", offsets.astype(np.uint32)),
        "tok.str_bytes": ("U8", np.frombuffer(b"".join(strings), np.uint8)),
        "tok.sorted": ("U32", np.array([i for _, i in order], np.uint32)),
        "tok.merges": ("U32", np.array(merges, np.uint32).reshape(-1, 4)),
        "tok.byte_ids": ("U32", np.array(byte_ids, np.uint32)),
        "tok.added": ("U32", np.array([i for _, i, _ in added], np.uint32)),
        "tok.added_flags": ("U8", np.array([f for _, _, f in added], np.uint8)),
    }
    return tables, {"metaspace": metaspace, "unk": vocab[model["unk_token"]]}


def declare_tables(writer: Writer, tables: dict) -> None:
    for name, (dtype, array) in tables.items():
        writer.declare(name, dtype, array.shape)


def put_tables(writer: Writer, tables: dict) -> None:
    for name, (_, array) in tables.items():
        writer.put(name, array)


def gemma3_config(cfg: dict) -> dict:
    if cfg.get("model_type") != "gemma3_text":
        fail(f"expected a gemma3_text config, got {cfg.get('model_type')!r}")
    unsupported = {
        "hidden_activation": cfg.get("hidden_activation") != "gelu_pytorch_tanh",
        "attention_bias": bool(cfg.get("attention_bias")),
        "attn_logit_softcapping": cfg.get("attn_logit_softcapping") is not None,
        "final_logit_softcapping": cfg.get("final_logit_softcapping") is not None,
        "rope_scaling": cfg.get("rope_scaling") is not None,
        "use_bidirectional_attention": bool(cfg.get("use_bidirectional_attention")),
    }
    if any(unsupported.values()):
        fail(f"unsupported Gemma3 settings: {[k for k, bad in unsupported.items() if bad]}")
    layers = cfg["num_hidden_layers"]
    pattern = cfg.get("sliding_window_pattern", 6)
    layer_types = cfg.get("layer_types") or [
        "sliding_attention" if (i + 1) % pattern else "full_attention" for i in range(layers)
    ]
    rope = cfg.get("rope_parameters") or {}
    theta = lambda kind, legacy, default: (rope.get(kind) or {}).get("rope_theta", cfg.get(legacy, default))
    if any((rope.get(k) or {}).get("rope_type", "default") != "default" for k in ("full_attention", "sliding_attention")):
        fail("only the default rope type is supported")
    eos = cfg["eos_token_id"]
    return {
        "hidden": cfg["hidden_size"],
        "layers": layers,
        "heads": cfg["num_attention_heads"],
        "kv_heads": cfg["num_key_value_heads"],
        "head_dim": cfg["head_dim"],
        "intermediate": cfg["intermediate_size"],
        "vocab": cfg["vocab_size"],
        "rms_eps": cfg["rms_norm_eps"],
        "full_theta": theta("full_attention", "rope_theta", 1_000_000.0),
        "local_theta": theta("sliding_attention", "rope_local_base_freq", 10_000.0),
        "window": cfg["sliding_window"],
        "sliding": [t == "sliding_attention" for t in layer_types],
        "attn_scale": cfg.get("query_pre_attn_scalar", 256) ** -0.5,
        "bos": cfg["bos_token_id"],
        "eos": eos if isinstance(eos, list) else [eos],
    }


# scorert name -> checkpoint name, per layer
GEMMA_NORMS = {
    "norm_attn": "input_layernorm", "norm_attn_post": "post_attention_layernorm",
    "norm_mlp": "pre_feedforward_layernorm", "norm_mlp_post": "post_feedforward_layernorm",
    "q_norm": "self_attn.q_norm", "k_norm": "self_attn.k_norm",
}
GEMMA_LINEARS = {
    "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
    "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj",
}


class Lora:
    def __init__(self, directory: Path):
        cfg = json.loads((directory / "adapter_config.json").read_text())
        bad = [k for k in ("use_rslora", "use_dora", "fan_in_fan_out", "modules_to_save", "alpha_pattern", "rank_pattern")
               if cfg.get(k)]
        if cfg.get("peft_type") != "LORA" or cfg.get("bias", "none") != "none" or bad:
            fail(f"unsupported adapter settings: {bad or cfg.get('peft_type')}")
        self.scale = cfg["lora_alpha"] / cfg["r"]
        self.tensors = Checkpoint(directory / "adapter_model.safetensors")
        self.used: set = set()

    def apply(self, name: str, weight: np.ndarray) -> np.ndarray:
        a, b = (f"base_model.model.{name}.lora_{side}.weight" for side in "AB")
        if a not in self.tensors:
            return weight
        self.used.update((a, b))
        return weight + np.float32(self.scale) * (self.tensors.f32(b) @ self.tensors.f32(a))

    def check_all_used(self) -> None:
        unused = set(self.tensors.header) - self.used
        if unused:
            fail(f"adapter tensors that match no weight: {sorted(unused)[:5]}")


def convert_gemma3(args: argparse.Namespace) -> None:
    base = Path(args.base)
    cfg = gemma3_config(json.loads((base / "config.json").read_text()))
    ckpt = Checkpoint(base / "model.safetensors")
    lora = Lora(Path(args.adapter)) if args.adapter else None
    # A fine-tune's own tokenizer can differ from the base model's (token flags), so prefer it.
    own = Path(args.adapter) / "tokenizer.json" if args.adapter else None
    tokenizer = Path(args.tokenizer) if args.tokenizer else own if own and own.is_file() else base / "tokenizer.json"
    require_control_tokens(tokenizer, ("<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>"))
    tables, tok_settings = tokenizer_tables(tokenizer, cfg["vocab"])
    decision = json.loads(Path(args.decision).read_text(encoding="utf-8")) if args.decision else None

    writer = Writer()
    declare_tables(writer, tables)
    layer_prefixes = [(f"layers.{i}.", f"model.layers.{i}.") for i in range(cfg["layers"])]
    for ours, theirs in layer_prefixes:
        for name, source in GEMMA_NORMS.items():
            writer.declare(ours + name, "F32", ckpt.shape(theirs + source + ".weight"))
        for name, source in GEMMA_LINEARS.items():
            writer.declare_weight(ours + name, args.quant, ckpt.shape(theirs + source + ".weight"))
    writer.declare("norm", "F32", ckpt.shape("model.norm.weight"))
    embed = "model.embed_tokens.weight"
    if ckpt.shape(embed) != (cfg["vocab"], cfg["hidden"]):
        fail(f"embedding shape {ckpt.shape(embed)} does not match the config")
    writer.declare_weight("embed", args.embed, ckpt.shape(embed))

    metadata = {"format": FORMAT_VERSION, "arch": "gemma3", "name": args.name, "notice": GEMMA_NOTICE,
                "model": cfg, "tokenizer": tok_settings, "decision": decision}
    writer.open(Path(args.out), metadata)
    put_tables(writer, tables)
    for ours, theirs in layer_prefixes:
        for name, source in GEMMA_NORMS.items():
            writer.put(ours + name, ckpt.f32(theirs + source + ".weight"))
        for name, source in GEMMA_LINEARS.items():
            w = ckpt.f32(theirs + source + ".weight")
            if lora:
                w = lora.apply(theirs + source, w)
            writer.put_weight(ours + name, args.quant, w)
        print(f"\r{ours[:-1]} of {cfg['layers']}", end="", file=sys.stderr)
    writer.put("norm", ckpt.f32("model.norm.weight"))
    for row in range(0, cfg["vocab"], 4096):
        writer.put_weight("embed", args.embed, ckpt.f32(embed, slice(row, row + 4096)), row)
    if lora:
        lora.check_all_used()
    writer.close()
    print(f"\nwrote {args.out}", file=sys.stderr)


VIGIL_RENAMES = {
    "encoder.embeddings.tok_embeddings.weight": "embed",
    "encoder.embeddings.norm.weight": "embed_norm",
    "encoder.final_norm.weight": "final_norm",
    "type_emb.weight": "type_emb",
    "scorer.0.weight": "scorer.norm", "scorer.0.bias": "scorer.norm_bias",
    "scorer.1.weight": "scorer.fc1", "scorer.1.bias": "scorer.fc1_bias",
    "scorer.3.weight": "scorer.fc2", "scorer.3.bias": "scorer.fc2_bias",
}
VIGIL_LAYER = {"attn_norm": "attn_norm", "attn.Wqkv": "qkv", "attn.Wo": "o",
               "mlp_norm": "mlp_norm", "mlp.Wi": "wi", "mlp.Wo": "wo"}
VIGIL_HEAD = {"self_attn.in_proj_weight": "qkv", "self_attn.in_proj_bias": "qkv_bias",
              "self_attn.out_proj.weight": "o", "self_attn.out_proj.bias": "o_bias",
              "norm1.weight": "norm1", "norm1.bias": "norm1_bias", "norm2.weight": "norm2", "norm2.bias": "norm2_bias",
              "linear1.weight": "ff1", "linear1.bias": "ff1_bias", "linear2.weight": "ff2", "linear2.bias": "ff2_bias"}


def convert_vigil(args: argparse.Namespace) -> None:
    root = Path(args.model)
    cfg = json.loads((root / "encoder/config.json").read_text())
    if cfg.get("model_type") != "modernbert" or cfg.get("attention_bias") or cfg.get("mlp_bias") or cfg.get("norm_bias"):
        fail("expected a ModernBERT encoder without biases")
    if cfg.get("hidden_activation") != "gelu":
        fail(f"unsupported activation {cfg.get('hidden_activation')!r}")
    decision = json.loads((root / "litert/vigil_spec.json").read_text())
    ckpt = Checkpoint(root / "model.safetensors")
    layers = cfg["num_hidden_layers"]
    every = cfg.get("global_attn_every_n_layers", 3)
    layer_types = cfg.get("layer_types") or ["sliding_attention" if i % every else "full_attention" for i in range(layers)]
    rope = cfg.get("rope_parameters") or {}
    theta = lambda kind, legacy: (rope.get(kind) or {}).get("rope_theta", cfg.get(legacy))
    head_layers = len({k.split(".")[2] for k in ckpt.header if k.startswith("head.layers.")})
    hidden = cfg["hidden_size"]
    model = {
        "hidden": hidden, "layers": layers, "heads": cfg["num_attention_heads"],
        "intermediate": cfg["intermediate_size"], "vocab": cfg["vocab_size"], "eps": cfg["norm_eps"],
        "full_theta": theta("full_attention", "global_rope_theta"),
        "local_theta": theta("sliding_attention", "local_rope_theta"),
        "window": cfg.get("local_attention", 128) // 2,
        "sliding": [t == "sliding_attention" for t in layer_types],
        "head_layers": head_layers, "head_heads": max(1, hidden // 64),
    }
    names = dict(VIGIL_RENAMES)
    for i in range(layers):
        for source, ours in VIGIL_LAYER.items():
            if not (i == 0 and source == "attn_norm"):
                names[f"encoder.layers.{i}.{source}.weight"] = f"layers.{i}.{ours}"
    for i in range(head_layers):
        for source, ours in VIGIL_HEAD.items():
            names[f"head.layers.{i}.{source}"] = f"head.{i}.{ours}"
    ignored = {k for k in ckpt.header if k.startswith("act_head.") or k == "temperature"}
    unknown = set(ckpt.header) - set(names) - ignored
    if unknown:
        fail(f"checkpoint has tensors this converter does not know: {sorted(unknown)[:5]}")

    require_control_tokens(root / "tokenizer/tokenizer.json", ("<bos>", "<eos>"))
    tables, tok_settings = tokenizer_tables(root / "tokenizer/tokenizer.json", cfg["vocab_size"])
    writer = Writer()
    declare_tables(writer, tables)
    ordered = sorted(names.items(), key=lambda kv: kv[1] == "embed")  # embedding table last
    for source, ours in ordered:
        writer.declare(ours, args.dtype.upper(), ckpt.shape(source))
    metadata = {"format": FORMAT_VERSION, "arch": "vigil", "name": args.name, "model": model,
                "tokenizer": tok_settings, "decision": decision}
    writer.open(Path(args.out), metadata)
    put_tables(writer, tables)
    for source, ours in ordered:
        writer.put(ours, ckpt.f32(source))
    writer.close()
    print(f"wrote {args.out}", file=sys.stderr)


def main(argv: list | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    g = sub.add_parser("gemma3", help="a Gemma 3 text model, optionally with a LoRA adapter merged in")
    g.add_argument("--base", required=True, help="Hugging Face model directory")
    g.add_argument("--adapter", help="PEFT LoRA adapter directory")
    g.add_argument("--tokenizer", help="tokenizer.json (default: the adapter's, else the base model's)")
    g.add_argument("--decision", help="decision spec JSON stored in the model (e.g. specs/example.json)")
    g.add_argument("--quant", choices=["q4", "q8", "f32"], default="q4", help="layer weights")
    g.add_argument("--embed", choices=["q4", "q8", "f32"], default="q8", help="embedding and output weights")
    g.add_argument("--name", default="gemma3")
    g.add_argument("--out", required=True)
    g.set_defaults(run=convert_gemma3)
    v = sub.add_parser("vigil", help="a Vigil (ModernBERT + decision head) release directory")
    v.add_argument("--model", required=True)
    v.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    v.add_argument("--name", default="vigil")
    v.add_argument("--out", required=True)
    v.set_defaults(run=convert_vigil)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
