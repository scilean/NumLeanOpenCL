#!/usr/bin/env python3
# Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
# Released under Apache 2.0 license as described in the file LICENSE.
"""The summary of the tuning data of one OpenCL device (`Benchmarks/Tuning/collect.sh`):

    python3 Benchmarks/Tuning/compare.py Benchmarks/Tuning/devices/<device> > summary.md

Reads `table-default.txt` (the generated kernels with the default tables, `gen`, and the hand-written ones, `hand`),
`table-tuned.txt` (the generated kernels with the tuned tables, `tuned`), `table-cublas.txt` when it exists, and
`tuning-v1.txt`. A line of a table is `RESULT <scalar> <op> <size> <side> <wall µs> <device µs> <checksum>`.

Sections:

* the tuned table against the default one (what changed);
* per scalar and operation, the wall time of `gen`, `tuned`, `hand` (and cuBLAS), and the ratios `tuned / gen`
  (below 1: the tuning helped) and `tuned / hand` (the gap of the generated kernels to the hand-written ones);
* **what the tuning did**: the geometric mean of `tuned / gen` per scalar and operation;
* **kernel problems** (what no table fixes): rows where `tuned` is more than 1.5 times `hand` (or cuBLAS) at a
  size where the call takes more than 50 µs;
* the rows that the time budget of `collect.sh` cut (`SKIPPED` lines), with the reason.
"""
import math
import os
import sys
from collections import defaultdict

DEFAULTS = {
    "f32": {"reduceOne": 32768, "reducePer": 8192, "reduceMin": 64, "reduceMax": 1024, "gemvRows": 512,
            "gemvLgSmall": 8, "gemvLg": 6, "gemmMinGroups": 64, "gemmMaxTile": 128, "cxRegB": 1, "cxMinGroups": 64},
}
DEFAULTS["c32"] = dict(DEFAULTS["f32"])
DEFAULTS["f64"] = dict(DEFAULTS["f32"], gemvLg=5, gemmMinGroups=4096, gemmMaxTile=32, cxRegB=0)
DEFAULTS["c64"] = dict(DEFAULTS["f64"], reduceOne=4096)
PREC = {"Float32": "f32", "Float64": "f64", "Complex32": "c32", "Complex64": "c64"}


def read_results(path, side=None):
    """{(scalar, op, size, side): wall µs}"""
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        w = line.split()
        if len(w) < 6 or w[0] != "RESULT":
            continue
        s = side or w[4]
        try:
            out[(w[1], w[2], int(w[3]), s)] = float(w[5])
        except ValueError:
            pass
    return out


def read_skipped(path, side=None):
    """{(scalar, op, size, side): reason}: the rows that the time budget cut (`SKIPPED` lines)."""
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        w = line.split()
        if len(w) >= 6 and w[0] == "SKIPPED":
            try:
                out[(w[1], w[2], int(w[3]), side or w[4])] = " ".join(w[5:])
            except ValueError:
                pass
    return out


def read_tuning(path):
    t = defaultdict(dict)
    if not os.path.exists(path):
        return t
    for line in open(path):
        w = line.split()
        if len(w) == 3 and w[0] in DEFAULTS:
            t[w[0]][w[1]] = int(w[2])
    return t


def fmt(x):
    if x is None:
        return ""
    return f"{x:.0f}" if x >= 100 else f"{x:.2f}"


def ratio(a, b):
    return None if a is None or b is None or b == 0 else a / b


def rfmt(r):
    return "" if r is None else f"{r:.2f}"


def main():
    d = sys.argv[1]
    res = {}
    res.update(read_results(os.path.join(d, "table-default.txt")))
    res.update(read_results(os.path.join(d, "table-tuned.txt")))
    res.update(read_results(os.path.join(d, "table-cublas.txt"), side="cublas"))
    cut = {}
    cut.update(read_skipped(os.path.join(d, "table-default.txt")))
    cut.update(read_skipped(os.path.join(d, "table-tuned.txt")))
    tun = read_tuning(os.path.join(d, "tuning-v1.txt"))
    name = os.path.basename(os.path.normpath(d))
    print(f"# Summary: {name}\n")
    info = os.path.join(d, "info.md")
    if os.path.exists(info):
        print("See `info.md` for the device and the run.\n")

    print("## The tuned table against the default one\n")
    print("| scalar | field | default | tuned |")
    print("|---|---|---:|---:|")
    changed = 0
    for p in ["f32", "f64", "c32", "c64"]:
        for k, v in DEFAULTS[p].items():
            tv = tun.get(p, {}).get(k)
            if tv is not None and tv != v:
                print(f"| {p} | {k} | {v} | **{tv}** |")
                changed += 1
    if changed == 0:
        print("| | (no entry changed) | | |")
    print()

    keys = sorted({(s, o, n) for (s, o, n, _) in list(res) + list(cut)})
    scalars = [s for s in ["Float32", "Float64", "Complex32", "Complex64"] if any(k[0] == s for k in keys)]
    gm = defaultdict(list)
    problems = []
    def cell(s, o, n, side):
        v = res.get((s, o, n, side))
        return "cut" if v is None and (s, o, n, side) in cut else fmt(v)

    if cut:
        print("Rows cut by the time budget of `collect.sh` are marked `cut` (the list is at the end).\n")
    for s in scalars:
        print(f"## {s}\n")
        has_cublas = any(k[0] == s and k[3] == "cublas" for k in res)
        hdr = "| op | size | gen (default) | tuned | hand |" + (" cuBLAS |" if has_cublas else "") + \
            " tuned / gen | tuned / hand |" + (" tuned / cuBLAS |" if has_cublas else "")
        print(hdr)
        print("|" + "---|" * 2 + "---:|" * (hdr.count("|") - 3))
        for (s2, o, n) in keys:
            if s2 != s:
                continue
            g = res.get((s, o, n, "gen"))
            t = res.get((s, o, n, "tuned"))
            h = res.get((s, o, n, "hand"))
            c = res.get((s, o, n, "cublas"))
            r1, r2, r3 = ratio(t, g), ratio(t, h), ratio(t, c)
            if r1 is not None:
                gm[(s, o)].append(r1)
            row = f"| {o} | {n} | {cell(s, o, n, 'gen')} | {cell(s, o, n, 'tuned')} | {cell(s, o, n, 'hand')} |" + \
                (f" {fmt(c)} |" if has_cublas else "") + \
                f" {rfmt(r1)} | {rfmt(r2)} |" + (f" {rfmt(r3)} |" if has_cublas else "")
            print(row)
            ref = min([x for x in [h, c] if x is not None], default=None)
            if t is not None and ref is not None and t > 50 and t > 1.5 * ref:
                problems.append((s, o, n, t, ref, t / ref))
        print()

    print("## What the tuning did\n")
    print("Geometric mean of `tuned / gen` (the generated kernels with the tuned table against the default one; below")
    print("`1`: faster). Rows within the noise of the device (a few percent) are not a finding.\n")
    print("| scalar | op | rows | tuned / gen |")
    print("|---|---|---:|---:|")
    for (s, o), rs in sorted(gm.items()):
        g = math.exp(sum(math.log(r) for r in rs) / len(rs))
        print(f"| {s} | {o} | {len(rs)} | {g:.2f} |")
    print()

    print("## Kernel problems (what no table fixes)\n")
    print("The generated kernels with the tuned table more than 1.5 times the faster of the hand-written kernels and")
    print("cuBLAS, at calls of more than 50 µs.\n")
    if not problems:
        print("None.\n")
    else:
        print("| scalar | op | size | tuned µs | reference µs | ratio |")
        print("|---|---|---:|---:|---:|---:|")
        for (s, o, n, t, r, x) in problems:
            print(f"| {s} | {o} | {n} | {fmt(t)} | {fmt(r)} | {x:.2f} |")
        print()

    print("## Rows cut by the time budget\n")
    if not cut:
        print("None: every row was measured.\n")
    else:
        print("`call-cap`: the last measured size of the series predicted a call longer than the cap; `budget`: the")
        print("process was past its share of the budget. Rows of fast devices that are missing here.\n")
        print("| scalar | op | size | side | reason |")
        print("|---|---|---:|---|---|")
        for (sc, o, n, side), why in sorted(cut.items()):
            print(f"| {sc} | {o} | {n} | {side} | {why} |")
        print()


if __name__ == "__main__":
    main()
