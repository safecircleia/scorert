#!/usr/bin/env python3
"""Compare a converted model's behaviour with the reference implementation, through the scorert CLI.

Inputs are local data files; nothing is sent anywhere and no chat text is printed.

    check_parity.py tokens --model gemma.scorert --tokenizer tokenizer.json --spec spec.json --records records.jsonl
    check_parity.py tokens --model vigil.scorert --tokenizer tokenizer.json --records records.jsonl --vigil
    check_parity.py gemma --base DIR --adapter DIR --spec spec.json --model gemma-f32.scorert --records records.jsonl
    check_parity.py vigil --ref DIR --vigil-repo DIR --model vigil.scorert --records records.jsonl

Records are JSON lines with "lines": [{"role", "text"}, ...].

Needs tokenizers below 1.0 (1.0 changed its API); gemma also torch, transformers and safetensors; vigil
also laya.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "target" / "release" / "scorert"


def cli(model: str, requests: list, *args: str) -> list:
    """Runs every request through one engine process and returns the responses."""
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests)
    done = subprocess.run([str(BINARY), model, *args], input=payload.encode(), capture_output=True, check=True)
    responses = [json.loads(line) for line in done.stdout.decode().splitlines()]
    if len(responses) != len(requests):
        sys.exit(f"{len(responses)} responses for {len(requests)} requests")
    failed = [r["error"] for r in responses if not r["ok"]]
    if failed:
        sys.exit(f"{len(failed)} requests failed, first: {failed[0]}")
    return responses


def records(path: str, limit: int | None) -> list:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit]


def load_spec(path: str | None) -> dict:
    """The decision spec the Gemma model was converted with."""
    if not path:
        sys.exit("--spec is required for a Gemma model")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def chat_prompt(lines: list, spec: dict) -> str:
    """The prompt for one chat window: the last `max_lines` messages under the spec's instruction."""
    user = (spec["user_prefix"] + "\n".join(line["text"] for line in lines[-spec["max_lines"]:])).strip()
    return f"<bos><start_of_turn>user\n{spec['system']}\n\n{user}<end_of_turn>\n<start_of_turn>model\n"


def vigil_state(lines: list) -> str:
    return "\n".join(f"{line['role']}: {line['text']}" for line in lines)


def check_tokens(args: argparse.Namespace) -> None:
    from tokenizers import Tokenizer

    reference = Tokenizer.from_file(args.tokenizer)
    if args.vigil:
        build = vigil_state
    else:
        spec = load_spec(args.spec)
        build = lambda lines: chat_prompt(lines, spec)
    texts = [build(r["lines"]) for r in records(args.records, args.limit)]
    if args.vigil:
        texts = [t.replace("<mask>", " ") for t in texts]
    want = [e.ids for e in reference.encode_batch(texts, add_special_tokens=False)]
    requests = [{"op": "tokenize", "text": t, "special": not args.vigil} for t in texts]
    got = [r["ids"] for r in cli(args.model, requests)]
    differ = [i for i, (a, b) in enumerate(zip(want, got)) if a != b]
    total = sum(map(len, want))
    longest = max(map(len, want))
    print(f"{len(texts)} texts, {total} reference tokens, longest {longest}: {len(differ)} differ")
    if differ:
        i = differ[0]
        at = next(k for k, (a, b) in enumerate(zip(want[i] + [None], got[i] + [None])) if a != b)
        print(f"first difference: record {i}, token {at}: {want[i][at:at + 4]} != {got[i][at:at + 4]}")
        sys.exit(1)


def merged_gemma(base: str, adapter: str):
    """The reference: transformers' Gemma 3 in fp32 with the LoRA adapter merged in."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32).eval()
    cfg = json.loads((Path(adapter) / "adapter_config.json").read_text())
    lora = load_file(Path(adapter) / "adapter_model.safetensors")
    names = {k.removesuffix(".lora_A.weight") for k in lora if k.endswith(".lora_A.weight")}
    with torch.no_grad():
        for key in names:
            weight = model.get_submodule(key.removeprefix("base_model.model.")).weight
            weight += cfg["lora_alpha"] / cfg["r"] * (lora[f"{key}.lora_B.weight"].float() @ lora[f"{key}.lora_A.weight"].float())
    return model


def check_gemma(args: argparse.Namespace) -> None:

    import torch
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(args.tokenizer or str(Path(args.adapter) / "tokenizer.json"))
    ids = lambda text: tok.encode(text, add_special_tokens=False).ids
    spec = load_spec(args.spec)
    end = ids("<end_of_turn>")[0]
    sequences = [ids(c) + [end] for c in spec["choices"]]
    prompts = [ids(chat_prompt(r["lines"], spec)) for r in records(args.records, None)]
    longest = sorted(prompts, key=len, reverse=True)[: args.longest]
    chosen = longest + random.Random(0).sample(prompts, args.random)

    model = merged_gemma(args.base, args.adapter)
    last = lambda seq: model(torch.tensor([seq]), use_cache=False, logits_to_keep=1).logits[0, -1]
    cases = []
    with torch.no_grad():
        for prompt in chosen:  # the greedy path through the fixed answers, scoring every branch
            alive, fed, depth = list(range(len(sequences))), [], 0
            while len(alive) > 1:
                children = sorted({sequences[c][depth] for c in alive})
                pick = children[0]
                if len(children) > 1:
                    logits = last(prompt + fed)[children]
                    cases.append(("branch", prompt + fed, children, logits.tolist()))
                    pick = children[int(logits.argmax())]
                fed.append(pick)
                alive = [c for c in alive if sequences[c][depth] == pick]
                depth += 1
        for prompt in longest[:2]:  # every logit of the vocabulary
            cases.append(("vocabulary", prompt, list(range(model.config.vocab_size)), last(prompt).tolist()))
    del model

    requests = [{"op": "score", "ids": seq, "candidates": c} for _, seq, c, _ in cases]
    got = cli(args.model, requests, "--threads", str(args.threads), "--max-context", "8192")
    worst = {"branch": 0.0, "vocabulary": 0.0}
    flips = 0
    for (kind, _, _, want), response in zip(cases, got):
        have = response["logits"]
        worst[kind] = max(worst[kind], max(abs(a - b) for a, b in zip(want, have)))
        flips += max(range(len(want)), key=want.__getitem__) != max(range(len(have)), key=have.__getitem__)
    print(f"{len(chosen)} prompts of {min(map(len, chosen))}-{max(map(len, chosen))} tokens "
          f"({sum(len(p) > 512 for p in chosen)} longer than the 512-token window), {len(cases)} evaluations")
    print(f"max logit difference: branches {worst['branch']:.2e}, whole vocabulary {worst['vocabulary']:.2e}; "
          f"{flips} different top tokens")
    print(f"scorert time per evaluation: {sum(r['ms'] for r in got) / len(got) / 1e3:.1f} s")


def check_vigil(args: argparse.Namespace) -> None:
    """Flags and probabilities on real weights, against laya in fp32 fed by Vigil's on-device reference
    (vigil/ondevice.py)."""
    import numpy as np
    import torch
    from laya.common import build_model
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    sys.path.insert(0, args.vigil_repo)
    from vigil.ondevice import OnDevice, decode_category

    root = Path(args.ref)
    spec = json.loads((root / "litert/vigil_spec.json").read_text())
    if spec.get("gate", "threshold") != "threshold":
        sys.exit("only the threshold gate is checked")
    reference = OnDevice(AutoTokenizer.from_pretrained(root / "tokenizer"), spec)
    model = build_model(json.loads((root / "rl_agent_config.json").read_text()), encoder_dir=str(root / "encoder"))
    model.load_state_dict(load_file(root / "model.safetensors"), strict=True)
    model = model.float().eval()
    torch.set_num_threads(args.threads)

    states = [vigil_state(r["lines"]) for r in records(args.records, None)]
    longest = sorted(states, key=len, reverse=True)[: args.longest]
    chosen = longest + random.Random(0).sample(states, args.random)
    want = []
    with torch.no_grad():
        for state in chosen:
            arrays = reference.encode(state)
            logits = []
            for r in range(2):  # each question alone, without the padding the fixed-size graph needs
                ids, mask, pos, marker_mask, qtype = (torch.from_numpy(a[r : r + 1]).long() for a in arrays)
                length = int(mask.sum())
                out = model(ids[:, :length], mask[:, :length], pos, marker_mask.bool(), qtype)[0]
                logits.append(out[0].numpy())
            probs, severity = decode_category(np.stack(logits), spec)
            want.append((dict(zip(spec["categories"], probs.tolist())), severity))
    del model

    requests = [{"op": "classify", "text": state} for state in chosen]
    got = cli(args.model, requests, "--threads", str(args.threads))
    worst_p = worst_severity = 0.0
    flag_differences = 0
    for (probs, severity), response in zip(want, got):
        flags = [c for c in spec["categories"] if probs[c] >= spec["thresholds"][c]]
        flag_differences += flags != response["flags"]
        benign = 1.0 - sum(probs.values())
        worst_p = max(worst_p, abs(benign - response["benign"]), *(abs(probs[c] - response["scores"][c]) for c in probs))
        worst_severity = max(worst_severity, abs(severity - response["severity"]))
    flagged = sum(bool(r["flags"]) for r in got)
    print(f"{len(chosen)} states ({sum(r['truncated'] for r in got)} longer than the window, {flagged} flagged): "
          f"{flag_differences} with different flags, max |dp| {worst_p:.2e}, max severity difference "
          f"{worst_severity:.2e}")
    print(f"scorert time per state: {sum(r['ms'] for r in got) / len(got) / 1e3:.2f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    t = sub.add_parser("tokens")
    t.add_argument("--model", required=True)
    t.add_argument("--tokenizer", required=True)
    t.add_argument("--records", required=True)
    t.add_argument("--spec", help="decision spec (Gemma models)")
    t.add_argument("--vigil", action="store_true")
    t.add_argument("--limit", type=int)
    t.set_defaults(run=check_tokens)
    g = sub.add_parser("gemma")
    g.add_argument("--base", required=True)
    g.add_argument("--adapter", required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--spec", required=True, help="decision spec the model was converted with")
    g.add_argument("--tokenizer")
    g.add_argument("--records", required=True)
    g.add_argument("--longest", type=int, default=3)
    g.add_argument("--random", type=int, default=5)
    g.add_argument("--threads", type=int, default=8)
    g.set_defaults(run=check_gemma)
    v = sub.add_parser("vigil")
    v.add_argument("--ref", required=True, help="the Vigil checkpoint directory that was converted")
    v.add_argument("--vigil-repo", required=True)
    v.add_argument("--model", required=True)
    v.add_argument("--records", required=True)
    v.add_argument("--longest", type=int, default=5)
    v.add_argument("--random", type=int, default=95)
    v.add_argument("--threads", type=int, default=4)
    v.set_defaults(run=check_vigil)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
