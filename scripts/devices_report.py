"""Summarises one session of scripts/devices.sh: devices_report.py SESSION_DIR [PHONES]

Prints, per phone, model and thread count, the first and median verdict times and the peak memory, and
compares each decision with this machine's replies (SESSION_DIR/host-<model>.jsonl). Exits 1 if a phone
reported a failure, did not finish or decided differently, or if fewer than PHONES phones returned results.
"""

import json
import re
import statistics
import sys
from pathlib import Path


def decision(reply):
    """What the model decided: the answer for Gemma, the flags for Vigil."""
    return reply["answer"] if "answer" in reply else sorted(reply["flags"])


def replies(lines):
    return [json.loads(line) for line in lines if line.startswith("{")]


def sections(text):
    """The results file split at its "== " headings."""
    parts = re.split(r"^== (.*)$", text, flags=re.MULTILINE)
    return [(name, body.splitlines()) for name, body in zip(parts[1::2], parts[2::2])]


def report(path, host):
    text = path.read_text(encoding="utf-8")
    problems = re.findall(r"^FAILED.*", text, flags=re.MULTILINE)
    if "\n== done" not in text:
        problems.append("did not finish")
    parts = sections(text)
    phone = dict(line.split("=", 1) for line in dict(parts)["phone"] if "=" in line)
    name = f"{phone.get('ro.product.model')} (API {phone.get('ro.build.version.sdk')})"
    tests = re.search(r"test result: \w+\. (\d+) passed; (\d+) failed", text)
    print(f"\n{name}: {phone.get('ro.soc.model') or phone.get('ro.board.platform')}, {phone.get('cores')} cores, "
          f"tests {tests.group(1) + ' passed, ' + tests.group(2) + ' failed' if tests else 'missing'}")
    for heading, lines in parts:
        run = re.match(r"run model=(\S+) threads=(\d+) requests=(\d+)", heading)
        if heading.startswith("load "):
            info = replies(lines)
            real = next((line.split()[0] for line in lines if line.endswith("system")), "?")
            print(f"  {heading[5:]}: {info[0]['kernels'] if info else '?'} kernels, load and info {real}")
        if not run:
            continue
        model, threads, asked = run.group(1), run.group(2), int(run.group(3))
        got = [r for r in replies(lines) if r.get("ok")]
        peak = next((int(line.split()[1]) // 1024 for line in lines if line.startswith("VmHWM")), None)
        if len(got) < asked:
            problems.append(f"{model}, {threads} threads: {len(got)} of {asked} answered")
        if not got:
            continue
        ms = [r["ms"] for r in got]
        later = sorted(ms[1:]) or ms
        line = (f"    threads {threads}: first {ms[0] / 1000:.2f} s, median {statistics.median(later) / 1000:.2f} s, "
                f"p90 {later[int(0.9 * (len(later) - 1))] / 1000:.2f} s, peak {peak} MiB")
        if model not in host:
            problems.append(f"{model}: no replies from this machine to compare with")
        elif len(host[model]) < len(got):
            problems.append(f"{model}: only {len(host[model])} replies from this machine to compare {len(got)} with")
        else:
            different = sum(decision(a) != decision(b) for a, b in zip(got, host[model]))
            line += f", {len(got) - different}/{len(got)} as on this machine"
            if different:
                problems.append(f"{model}, {threads} threads: {different} decisions differ")
        print(line)
    for problem in problems:
        print(f"  PROBLEM: {problem}")
    return not problems


def main():
    results = Path(sys.argv[1])
    host = {p.name[len("host-"):-len(".jsonl")]: replies(p.read_text(encoding="utf-8").splitlines())
            for p in results.glob("host-*.jsonl")}
    files = sorted(results.rglob("results.txt"))
    good = [report(path, host) for path in files]
    expected = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    if len(files) < expected:
        print(f"\nPROBLEM: results from {len(files)} of {expected} phones")
        sys.exit(1)
    sys.exit(0 if all(good) else 1)


if __name__ == "__main__":
    main()
