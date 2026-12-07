#!/usr/bin/env python3
# Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
# Released under Apache 2.0 license as described in the file LICENSE.
"""The tables of `docs/performance/device.md` from the `RESULT` lines of `lake exe ringBenchmark` and of
`Benchmarks/cublas/cublas_bench`:

    lake exe ringBenchmark > ring.txt
    NUMLEAN_OPENCL_FMA=1 lake exe ringBenchmark --sides hand | sed 's/ hand / handfma /' > ring_fma.txt
    Benchmarks/cublas/cublas_bench > cublas.txt
    python3 Benchmarks/ring_table.py ring.txt ring_fma.txt cublas.txt > tables.md

A line is `RESULT <scalar> <op> <size> <side> <wall µs> <device µs> <checksum>`. One table per scalar, one row per
operation and size, times in µs per call: the wall time of the hand-written kernels (`hand`; `handfma`: with
fused multiply-add in the reductions, `NUMLEAN_OPENCL_FMA=1`), of the generated kernels (`gen`) and of cuBLAS, the
ratios, and the device time of the two sides of this library.
"""
import sys
from collections import OrderedDict


def fmt(x):
    if x is None:
        return ""
    if x >= 100000:
        return f"{x:.0f}"
    if x >= 100:
        return f"{x:.0f}"
    return f"{x:.2f}"


def ratio(a, b):
    return "" if a is None or b is None or b == 0 else f"{a / b:.2f}"


def main(paths):
    data = OrderedDict()
    for path in paths:
        for line in open(path):
            p = line.split()
            if len(p) < 7 or p[0] != "RESULT":
                continue
            data.setdefault(p[1], OrderedDict()).setdefault((p[2], int(p[3])), {})[p[4]] = (float(p[5]), float(p[6]))
    order = ["axpy", "scal", "dot", "sum", "gemv", "ger", "gemm"]
    for scalar, rows in data.items():
        print(f"\n### {scalar}\n")
        print("| operation | size | hand-written | hand-written, FMA | generated | cuBLAS | gen / hand | "
              "gen / hand FMA | hand FMA / cuBLAS | gen / cuBLAS | hand-written device | generated device |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for op in order:
            for (o, size), sides in rows.items():
                if o != op:
                    continue
                w = {k: v[0] for k, v in sides.items()}
                d = {k: v[1] for k, v in sides.items()}
                h, f, g, c = w.get("hand"), w.get("handfma"), w.get("gen"), w.get("cublas")
                print(f"| {op} | {size} | {fmt(h)} | {fmt(f)} | {fmt(g)} | {fmt(c)} | {ratio(g, h)} | {ratio(g, f)} | "
                      f"{ratio(f, c)} | {ratio(g, c)} | {fmt(d.get('hand'))} | {fmt(d.get('gen'))} |")


if __name__ == "__main__":
    main(sys.argv[1:])
