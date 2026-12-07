#!/bin/sh
# Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
# Released under Apache 2.0 license as described in the file LICENSE.
# The tuning data of one OpenCL device: runs the tuner of the backend (`lake exe tuneOpenCL`) and the benchmark of the
# tensor algebra (`lake exe ringBenchmark`) with the default tables and with the tuned ones, against the hand-written
# kernels (and cuBLAS when its harness builds), and writes everything into `Benchmarks/Tuning/devices/<device>/`
# (`Benchmarks/Tuning/README.md` says what the files are and how to send them).
#
# Usage: Benchmarks/Tuning/collect.sh [--no-tune] [--quick] [--budget=SECONDS]
#   --no-tune   keep the `tuning-v1.txt` that the device directory already has (do not run the tuner again)
#   --quick     a short run (fewer sizes and trials; for trying the script, not for data)
#   --budget=S  the time of the whole collection, builds included (default 900 s, or NUMLEAN_COLLECT_BUDGET)
# Environment: NUMLEAN_OPENCL_DEVICE selects the device as for every program of the library (default: the first GPU);
# DEVICE_DIR names the directory of the device for --no-tune; NUMLEAN_COLLECT_BUDGET the budget in seconds;
# NUMLEAN_COLLECT_MAX_CALL_MS the cap on one call (default: budget / 150, 6 s for 900 s).
#
# **The time budget.** A series (one scalar, side and operation) stops growing at the first size whose call the last
# measured size predicts longer than the cap (`ringBenchmark --max-call-ms`; the tuner the same with a quarter of
# it, `NUMLEAN_TUNE_MAX_CALL_MS`); a call longer than 0.3 s is timed by one or two single calls; and every operation
# gets an equal share of what is left of the budget after the builds and the tuner, two thirds for the pass with the
# default tables (two sides) and the rest for the tuned one (`ringBenchmark --deadline-s`). A row cut either way is
# a `SKIPPED … <reason>` line of the table, `cut` in `summary.md`, so the tables of all devices have the same rows.
#
# Nothing is written into the cache of the user (`~/.cache/numlean`): the tuner writes into a temporary directory, the
# file is copied into the device directory. The tables are fixed when NumLeanOpenCL is built
# (`NumLeanOpenCL/Kernel/Tuning/Built.lean`), so the benchmark is built twice, with `NUMLEAN_TUNING_OPENCL=default` and
# with `NUMLEAN_TUNING_OPENCL=<that file>`; the checkout is left built with the tuned table, and the next `lake build`
# without the variable goes back to the default one. Run it on an idle machine on mains power; it takes at most its
# budget (15 minutes by default; the rows that do not fit are marked as cut, see below).
set -e
cd "$(dirname "$0")/../.."
TUNE=1
QUICK=""
BUDGET="${NUMLEAN_COLLECT_BUDGET:-900}"
for a in "$@"; do
  case "$a" in
    --no-tune) TUNE=0 ;;
    --quick) QUICK="--quick" ;;
    --budget=*) BUDGET="${a#--budget=}" ;;
    *) echo "collect.sh: unknown argument $a" >&2; exit 2 ;;
  esac
done
START=$(date +%s)
elapsed() { echo $(( $(date +%s) - START )); }
MAXCALL_MS="${NUMLEAN_COLLECT_MAX_CALL_MS:-$(( BUDGET * 1000 / 150 ))}"

lake build tuneOpenCL >&2
BIN=.lake/build/bin
# the executables link the runtime of this library dynamically (`lake exe` sets this path)
LD_LIBRARY_PATH="$(pwd)/.lake/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_LIBRARY_PATH
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# the device as the tuner names it: the directory `--out` makes for it
LOAD0="$(cut -d' ' -f1-3 /proc/loadavg)"
if [ "$TUNE" = 1 ]; then
  T0=$(date +%s)
  NUMLEAN_TUNE_MAX_CALL_MS=$(( MAXCALL_MS / 4 )) NUMLEAN_TUNE_RAW="$TMP/tune-raw.txt" \
    "$BIN/tuneOpenCL" $QUICK --out "$TMP/out" >&2
  echo "$(( $(date +%s) - T0 ))" > "$TMP/tune-seconds"
  SAFE="$(ls "$TMP/out/opencl")"
  DIR="Benchmarks/Tuning/devices/$SAFE"
  mkdir -p "$DIR"
  cp "$TMP/out/opencl/$SAFE/tuning-v1.txt" "$DIR/tuning-v1.txt"
  cp "$TMP/tune-raw.txt" "$DIR/tune-raw.txt"
else
  # the device directory: DEVICE_DIR, else the only one there is
  SAFE="${DEVICE_DIR:-$(ls Benchmarks/Tuning/devices 2>/dev/null)}"
  case "$SAFE" in
    *"
"*|"") echo "collect.sh: --no-tune needs DEVICE_DIR=<a directory of Benchmarks/Tuning/devices>" >&2; exit 1 ;;
  esac
  DIR="Benchmarks/Tuning/devices/$SAFE"
fi
[ -e "$DIR/tuning-v1.txt" ] || { echo "collect.sh: no $DIR/tuning-v1.txt (run without --no-tune)" >&2; exit 1; }
TUNED="$(pwd)/$DIR/tuning-v1.txt"
# the benchmark under the two tables: two builds
NUMLEAN_TUNING_OPENCL=default lake build ringBenchmark >&2
cp "$BIN/ringBenchmark" "$TMP/bench-default"
NUMLEAN_TUNING_OPENCL="$TUNED" lake build ringBenchmark >&2
cp "$BIN/ringBenchmark" "$TMP/bench-tuned"
echo "collect.sh: $SAFE -> $DIR" >&2

# The two tables operation by operation, one right after the other, so that both see the same state of the device
# (its clock follows its temperature). Each operation gets an equal share of what is left of the budget (a reserve
# kept for cuBLAS), two thirds of it for the default pass; at least 5 s per operation.
: > "$DIR/table-default.txt"
: > "$DIR/table-tuned.txt"
# cuBLAS runs on the NVIDIA GPU whatever the device: measured only when the device is one (`NVIDIA_CUDA___…`)
NVIDIA=0
case "$SAFE" in NVIDIA_CUDA*) NVIDIA=1 ;; esac
RESERVE=0
[ "$NVIDIA" = 1 ] && [ -e "${CUDA_HOME:-/usr/local/cuda}/include/cublas_v2.h" ] && RESERVE=$(( BUDGET / 15 ))
TMEAS=$(elapsed)
OPS="axpy scal dot sum gemv ger gemm"
LEFT=7
for op in $OPS; do
  SHARE=$(( (BUDGET - $(elapsed) - RESERVE) / LEFT ))
  [ "$SHARE" -ge 5 ] || SHARE=5
  DDL=$(( SHARE * 2 / 3 ))
  echo "collect.sh: $op: the default tables (generated and hand-written kernels, ${DDL} s), then the tuned tables" >&2
  T1=$(date +%s)
  "$TMP/bench-default" $QUICK --ops "$op" --sides gen,hand --max-call-ms "$MAXCALL_MS" --deadline-s "$DDL" \
    2>> "$TMP/default.log" | grep '^RESULT\|^SKIPPED' >> "$DIR/table-default.txt" || true
  TDL=$(( SHARE - ($(date +%s) - T1) ))
  [ "$TDL" -ge $(( SHARE / 3 )) ] || TDL=$(( SHARE / 3 ))
  "$TMP/bench-tuned" $QUICK --ops "$op" --sides gen --max-call-ms "$MAXCALL_MS" --deadline-s "$TDL" \
    2>> "$TMP/tuned.log" | grep '^RESULT\|^SKIPPED' | sed 's/ gen / tuned /' >> "$DIR/table-tuned.txt" || true
  LEFT=$(( LEFT - 1 ))
done
TMEAS=$(( $(elapsed) - TMEAS ))
CUBLAS="not measured (no CUDA toolkit: Benchmarks/cublas/build.sh)"
[ "$NVIDIA" = 1 ] || CUBLAS="not measured (not an NVIDIA device)"
if [ "$NVIDIA" = 1 ] && Benchmarks/cublas/build.sh >/dev/null 2>&1; then
  CB=$(( BUDGET - $(elapsed) ))
  [ "$CB" -ge 10 ] || CB=10
  echo "collect.sh: cuBLAS (at most ${CB} s)" >&2
  if timeout "$CB" stdbuf -oL Benchmarks/cublas/cublas_bench > "$DIR/table-cublas.txt" 2> "$TMP/cublas.log"; then
    CUBLAS="measured"
  else
    CUBLAS="cut or failed after ${CB} s (the rows it printed are kept)"
  fi
fi
CUT="$(cat "$DIR/table-default.txt" "$DIR/table-tuned.txt" | grep -c '^SKIPPED' || true)"
LOAD1="$(cut -d' ' -f1-3 /proc/loadavg)"

{
  echo "# $SAFE"
  echo
  echo "* Collected $(date -u '+%Y-%m-%d %H:%M UTC') by \`Benchmarks/Tuning/collect.sh $*\`, NumLeanOpenCL commit \`$(git rev-parse --short HEAD)\`$(git diff --quiet HEAD -- lakefile.lean NumLeanOpenCL Tools Benchmarks/RingBenchmark.lean c || echo ' (with local changes)'); NumLean \`$(sed -n 's/.*require NumLean from git .* @ "\([0-9a-f]\{8\}\).*/\1/p' lakefile.lean)\`."
  echo "* The device, as the runtime reports it:"
  echo
  echo '```'
  "$BIN/ringBenchmark" --ops none --sides none 2>/dev/null | grep -v '^RESULT' | head -20
  echo '```'
  echo
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "* nvidia-smi: $(nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit,pstate --format=csv,noheader 2>/dev/null | head -1)."
  fi
  echo "* Host: $(sed -n 's/^model name[^:]*: *//p' /proc/cpuinfo | head -1); OS $(uname -sr); power: $(cat /sys/class/power_supply/A*/online 2>/dev/null | head -1 | sed 's/1/mains/; s/0/battery/' || echo unknown)."
  echo "* cuBLAS: $CUBLAS."
  echo "* Time budget: ${BUDGET} s (\`--budget\`, \`NUMLEAN_COLLECT_BUDGET\`), the cap on one call ${MAXCALL_MS} ms (the tuner $(( MAXCALL_MS / 4 )) ms); the collection took $(elapsed) s, the tables ${TMEAS} s; ${CUT} rows cut (\`summary.md\`, the last section)."
  [ -e "$TMP/tune-seconds" ] && echo "* The tuner took $(cat "$TMP/tune-seconds") s."
  echo "* Load average (1, 5, 15 min) at the start: $LOAD0; at the end: $LOAD1."
} > "$DIR/info.md"

python3 -I Benchmarks/Tuning/compare.py "$DIR" > "$DIR/summary.md"
echo "collect.sh: wrote $DIR (info.md, summary.md, tuning-v1.txt, tune-raw.txt, table-*.txt)" >&2
