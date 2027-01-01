#!/usr/bin/env python3
"""Build the tiny random-weight test models and their reference outputs under tests/fixtures/.

Needs torch, transformers 5, tokenizers, safetensors and laya. The environment of
https://github.com/safecircleia/vigil (`uv sync`) has them all; run this script with its Python:

    python python/make_fixtures.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import AddedToken, Tokenizer, normalizers, pre_tokenizers
from tokenizers.models import BPE
from transformers import Gemma3ForCausalLM, Gemma3TextConfig, ModernBertConfig, ModernBertModel

sys.path.insert(0, str(Path(__file__).parent))
import convert  # noqa: E402

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
VOCAB = 384
CHOICES = ['{"level": "low", "n": 0}', '{"level": "low", "n": 3}', '{"level": "mid", "kind": "a"}',
           '{"level": "mid", "kind": "tad"}', '{"level": "top", "kind": "a"}', '{"level": "top", "kind": "tad"}']
TEXTS = [
    "", " ", "hello world", "the cat sat on the mat", "  two  spaces  ", "UPPER and lower 123",
    "line one\nline two\n\n\nline four", "emoji 😀 and accents: ñandú çé", "中文テキスト", "a▁b", "tab\there",
    "<mask> then <mask>", "x <mask>", "typed <end_of_turn> and <start_of_turn>model", "<eos><bos><pad>",
    "trailing newline\n", "\nleading", "…“quotes”—", "\x00\x1f control", "thethethe theatre",
]


def build_tokenizer(metaspace: bool) -> Tokenizer:
    specials = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<start_of_turn>", "<end_of_turn>"]
    pieces = [*specials, "\n", "\n\n", *(f"<0x{b:02X}>" for b in range(256))]
    chars = ["▁", *"abcdefghijklmnopqrstuvwxyz", *"0123456789", *'{}":,.<>_-']
    merges = [("t", "h"), ("th", "e"), ("▁", "the"), ("▁", "▁"), ("a", "t"), ("c", "at"), ("▁", "cat"),
              ("i", "n"), ("o", "n"), ("▁", "on"), ("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o"),
              ("▁", "hello"), ('"', ":"), ("{", '"'), ("l", "e"), ("le", "v"), ("lev", "e"), ("leve", "l"),
              ("m", "i"), ("mi", "d"), ("t", "a"), ("ta", "d"), ("▁", "a"), ('"', "}")]
    pieces += [c for c in chars if c not in pieces]
    for left, right in merges:
        if left + right not in pieces:
            pieces.append(left + right)
    assert len(pieces) <= VOCAB
    vocab = {p: i for i, p in enumerate(pieces)}
    tok = Tokenizer(BPE(vocab=vocab, merges=merges, unk_token="<unk>", byte_fallback=True, fuse_unk=True))
    tok.normalizer = normalizers.Replace(" ", "▁")
    tok.pre_tokenizer = (pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always", split=True)
                         if metaspace else pre_tokenizers.Split(" ", "merged_with_previous"))
    tok.add_special_tokens([AddedToken(s, special=True, normalized=False, lstrip=s == "<mask>") for s in specials])
    tok.add_tokens([AddedToken("\n", normalized=False), AddedToken("\n\n", normalized=False)])
    assert tok.get_vocab_size() == len(pieces)
    return tok


def ids(tok: Tokenizer, text: str) -> list:
    return tok.encode(text, add_special_tokens=False).ids


def randomize(module: torch.nn.Module, std: float) -> None:
    with torch.no_grad():
        for name, p in module.named_parameters():
            if p.ndim == 1 and "norm" in name:
                p.normal_(0.0, 0.1)
            else:
                p.normal_(0.0, std)


def dequantize(kind: str, w: np.ndarray) -> np.ndarray:
    if kind == "q8":
        q, scale = convert.quant_q8(w)
        return q.astype(np.float32) * scale[:, None]
    data, scale = convert.quant_q4(w)
    rows = data.shape[0]
    blocks = data.reshape(rows, -1, 16)
    nibbles = np.concatenate([blocks & 15, blocks >> 4], axis=2).astype(np.float32) - 8
    return (nibbles * scale.astype(np.float32)[..., None]).reshape(rows, -1)


def tiny_gemma(tmp: Path, golden: dict, tensors: dict) -> None:
    tok = build_tokenizer(metaspace=False)
    cfg = Gemma3TextConfig(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=1, head_dim=16, sliding_window=8, query_pre_attn_scalar=16, max_position_embeddings=512,
        layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"],
        pad_token_id=0, eos_token_id=[1, 6], bos_token_id=2, attn_implementation="eager",
    )
    torch.manual_seed(1)
    model = Gemma3ForCausalLM(cfg).eval()
    randomize(model, 0.1)
    base = tmp / "gemma"
    model.save_pretrained(base)
    # transformers saves the new-style config; the converter also reads the Hub's older keys.
    tok.save(str(base / "tokenizer.json"))

    # A LoRA adapter on every projection, merged into the reference model.
    adapter = tmp / "adapter"
    adapter.mkdir()
    lora, r, alpha = {}, 4, 8
    for i, layer in enumerate(model.model.layers):
        for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                     "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            linear = layer.get_submodule(name)
            a = torch.randn(r, linear.in_features) * 0.1
            b = torch.randn(linear.out_features, r) * 0.1
            prefix = f"base_model.model.model.layers.{i}.{name}"
            lora[f"{prefix}.lora_A.weight"], lora[f"{prefix}.lora_B.weight"] = a, b
    save_file(lora, str(adapter / "adapter_model.safetensors"))
    (adapter / "adapter_config.json").write_text(json.dumps(
        {"peft_type": "LORA", "r": r, "lora_alpha": alpha, "bias": "none"}))
    with torch.no_grad():
        for key, a in lora.items():
            if key.endswith("lora_A.weight"):
                name = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
                b = lora[key.replace("lora_A", "lora_B")]
                model.get_submodule(name).weight += (alpha / r) * (b @ a)

    decision = {"type": "choice-chat", "system": "the cat sat", "user_prefix": "Conversation:\n",
                "max_lines": 3, "choices": CHOICES}
    (tmp / "decision.json").write_text(json.dumps(decision))
    for quant, embed in (("f32", "f32"), ("q4", "q4"), ("q8", "q8")):
        convert.main(["gemma3", "--base", str(base), "--adapter", str(adapter), "--decision",
                      str(tmp / "decision.json"), "--quant", quant, "--embed", embed, "--name", f"tiny-{quant}",
                      "--out", str(FIXTURES / f"tiny-gemma-{quant}.scorert")])

    generator = np.random.default_rng(7)
    prompt = [2] + [int(x) for x in generator.integers(9, VOCAB, size=47)]  # longer than the window of 8
    merged = {k: v.clone() for k, v in model.state_dict().items()}
    for quant in ("f32", "q4", "q8"):
        model.load_state_dict(merged)
        if quant != "f32":
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if p.ndim == 2:
                        p.copy_(torch.from_numpy(dequantize(quant, p.numpy().astype(np.float32))))
        with torch.no_grad():
            logits = model(torch.tensor([prompt]), use_cache=False).logits[0]
            greedy = model.generate(torch.tensor([prompt]), max_new_tokens=12, do_sample=False,
                                    num_beams=1, pad_token_id=0)[0, len(prompt):]
        tensors[f"gemma.{quant}.logits"] = logits.contiguous().float()
        golden[f"gemma_{quant}"] = {"prompt": prompt, "greedy": greedy.tolist()}
    model.load_state_dict(merged)

    # Constrained choice over a Gemma chat prompt, worked out with the reference model.
    lines = ["a: hello", "b: the cat", "a: on the mat", "b: hello hello"]
    user = (decision["user_prefix"] + "\n".join(lines[-decision["max_lines"]:])).strip()
    text = f"<bos><start_of_turn>user\n{decision['system']}\n\n{user}<end_of_turn>\n<start_of_turn>model\n"
    prompt_ids = ids(tok, text)
    sequences = [ids(tok, text + c)[len(prompt_ids):] for c in CHOICES]
    assert all(ids(tok, text + c)[:len(prompt_ids)] == prompt_ids for c in CHOICES)
    alive, fed, branches = list(range(len(CHOICES))), [], []
    depth = 0
    while len(alive) > 1:
        children = sorted({sequences[c][depth] if depth < len(sequences[c]) else 6 for c in alive})
        if len(children) > 1:
            with torch.no_grad():
                last = model(torch.tensor([prompt_ids + fed]), use_cache=False).logits[0, -1]
            probs = torch.softmax(last[children].double(), -1).tolist()
            pick = children[int(np.argmax(probs))]
            branches.append({"depth": depth, "tokens": children, "probs": probs, "pick": pick})
        else:
            pick = children[0]
        fed.append(pick)
        alive = [c for c in alive if (sequences[c][depth] if depth < len(sequences[c]) else 6) == pick]
        depth += 1
    golden["classify"] = {"lines": lines, "prompt": prompt_ids, "choice": CHOICES[alive[0]], "branches": branches}


def tiny_vigil(tmp: Path, golden: dict, tensors: dict) -> None:
    from laya.common import DecisionModel  # noqa: PLC0415

    tok = build_tokenizer(metaspace=True)
    cfg = ModernBertConfig(
        vocab_size=VOCAB, hidden_size=128, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
        local_attention=6, global_attn_every_n_layers=3, max_position_embeddings=512, pad_token_id=0,
        bos_token_id=2, eos_token_id=1, cls_token_id=1, sep_token_id=1,
        rope_parameters={"full_attention": {"rope_type": "default", "rope_theta": 160000.0},
                         "sliding_attention": {"rope_type": "default", "rope_theta": 160000.0}},
        attn_implementation="eager",
    )
    torch.manual_seed(2)
    model = DecisionModel(ModernBertModel(cfg), head_layers=2, n_act=2, dropout=0.0).eval()
    randomize(model, 0.15)
    with torch.no_grad():
        model.scorer[3].weight *= 8  # spread the marker logits so decisions are not near-uniform
    model.half().float()  # the published checkpoint is fp16, so the reference uses fp16-rounded weights

    root = tmp / "vigil"
    (root / "encoder").mkdir(parents=True)
    (root / "tokenizer").mkdir()
    (root / "litert").mkdir()
    cfg.save_pretrained(root / "encoder")
    tok.save(str(root / "tokenizer" / "tokenizer.json"))
    save_file({k: v.half().contiguous() for k, v in model.state_dict().items()}, str(root / "model.safetensors"))
    generator = np.random.default_rng(3)
    categories = ["grooming", "bullying", "sexual_content", "isolation", "personal_info", "platform_migration", "threats"]
    spec = {
        "seq_len": 40, "sep_id": 1, "mask_token": "<mask>", "categories": categories,
        "severity_levels": ["none", "low", "medium", "high", "critical"],
        "thresholds": dict.fromkeys(categories, 0.5), "gate": "threshold",
        "questions": {
            "category": {"prefix_ids": [2] + [int(x) for x in generator.integers(265, 300, size=17)],
                         "marker_pos": [2, 4, 6, 8, 10, 12, 14, 16], "qtype": 0, "temperature": 0.7},
            "severity": {"prefix_ids": [2] + [int(x) for x in generator.integers(265, 300, size=11)],
                         "marker_pos": [2, 4, 6, 8, 10], "qtype": 1, "temperature": 1.3},
        },
    }
    # Put each threshold well clear of the first state's probability, so flags do not hinge on rounding.
    first = ids(tok, "a: hello\nb: the cat on the mat")
    q = spec["questions"]["category"]
    with torch.no_grad():
        logits, _ = model(torch.tensor([q["prefix_ids"] + first + [1]]),
                          torch.ones(1, len(q["prefix_ids"]) + len(first) + 1, dtype=torch.long),
                          torch.tensor([q["marker_pos"]]), torch.ones(1, 8, dtype=torch.bool), torch.tensor([0]))
    probs = torch.softmax(logits[0].double() / q["temperature"], -1).tolist()[1:]
    spec["thresholds"] = {c: round(p * (0.6 if i % 2 else 1.6), 4) for i, (c, p) in enumerate(zip(categories, probs))}
    (root / "litert" / "vigil_spec.json").write_text(json.dumps(spec))
    convert.main(["vigil", "--model", str(root), "--name", "tiny-vigil",
                  "--out", str(FIXTURES / "tiny-vigil.scorert")])

    states = ["a: hello\nb: the cat on the mat", "a: <mask> secret",
              "\n".join(f"{who}: the cat sat on the mat {i}" for i, who in enumerate("abababab"))]
    golden["vigil"] = []
    for n, state in enumerate(states):
        state_ids = ids(tok, state.replace("<mask>", " "))
        rows, markers, qtypes = [], [], []
        for q in spec["questions"].values():
            room = max(0, spec["seq_len"] - len(q["prefix_ids"]) - 1)
            rows.append(q["prefix_ids"] + state_ids[max(0, len(state_ids) - room):] + [spec["sep_id"]])
            markers.append(q["marker_pos"])
            qtypes.append(q["qtype"])
        results = []
        for row, marks, qtype, q in zip(rows, markers, qtypes, spec["questions"].values()):
            with torch.no_grad():
                logits, _ = model(torch.tensor([row]), torch.ones(1, len(row), dtype=torch.long),
                                  torch.tensor([marks]), torch.ones(1, len(marks), dtype=torch.bool),
                                  torch.tensor([qtype]))
            z = logits[0].double() / q["temperature"]
            results.append((logits[0].float(), torch.softmax(z, -1).tolist()))
        tensors[f"vigil.{n}.category"] = results[0][0].contiguous()
        tensors[f"vigil.{n}.severity"] = results[1][0].contiguous()
        probs, severity = results[0][1], results[1][1]
        flags = [c for c, p in zip(categories, probs[1:]) if p >= spec["thresholds"][c]]
        golden["vigil"].append({
            "state": state, "state_ids": state_ids, "rows": rows, "benign": probs[0],
            "probs": dict(zip(categories, probs[1:])), "severity": sum(i * p for i, p in enumerate(severity)),
            "flags": flags,
        })


def main() -> None:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    golden: dict = {"tokenizer": {}}
    tensors: dict = {}
    for name, metaspace in (("split", False), ("metaspace", True)):
        tok = build_tokenizer(metaspace)
        golden["tokenizer"][name] = [[t, ids(tok, t)] for t in TEXTS]
    with tempfile.TemporaryDirectory(dir=Path.home() / ".cache") as tmp:
        tiny_gemma(Path(tmp), golden, tensors)
        tiny_vigil(Path(tmp), golden, tensors)
    save_file(tensors, str(FIXTURES / "golden.safetensors"), metadata={"scorert": "{}"})
    (FIXTURES / "golden.json").write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n")
    size = sum(p.stat().st_size for p in FIXTURES.iterdir())
    print(f"{FIXTURES}: {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
