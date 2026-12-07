#!/bin/sh
# Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
# Released under Apache 2.0 license as described in the file LICENSE.
# The tuning of the device kernels is fixed when NumLeanOpenCL is built (`NumLeanOpenCL/Kernel/Tuning/Built.lean`): a
# new setting must make the table, and every module that imports it, out of date, so that two modules elaborated
# under two settings are never imported together without rebuilding one of them. The checks run
# `lake build --no-build` (exit code 3: a target is out of date; nothing is built):
#   1. up to date under the setting of this build;
#   2. under another file, and under a directory with a table for one device, the table and a module that imports
#      it (`NumLeanOpenCL.Kernel.Ring`) are out of date;
#   3. a setting that names no file is an error of the build that names it;
#   4. back under the setting of this build, up to date again.
# Run it after `lake build`: `Tests/tuning-build.sh`.
set -u
cd "$(dirname "$0")/.."
T="$(mktemp -d)"
trap 'lake build --no-build NumLeanOpenCL.Kernel.Tuning.Built >/dev/null 2>&1; rm -rf "$T"' EXIT
fail=0
check() {
  if [ "$2" = "$3" ]; then echo "tuning-build: $1: ok"; else echo "tuning-build: $1: exit $3, expected $2"; fail=1; fi
}
nobuild() { lake build --no-build NumLeanOpenCL.Kernel.Tuning.Built NumLeanOpenCL.Kernel.Ring > "$T/out" 2>&1; echo $?; }

check "up to date under this setting" 0 "$(nobuild)"
printf 'numlean-opencl-tuning 1\nf64 gemvLg 5\n' > "$T/other.txt"
r="$(NUMLEAN_TUNING_OPENCL="$T/other.txt" nobuild)"
check "another file: out of date" 3 "$r"
grep -q 'NumLeanOpenCL.Kernel.Tuning.Built' "$T/out" || { echo "tuning-build: the built table is not named"; fail=1; }
mkdir -p "$T/dir/opencl/Some_platform___Some_device"
cp "$T/other.txt" "$T/dir/opencl/Some_platform___Some_device/tuning-v1.txt"
r="$(NUMLEAN_TUNING_OPENCL="$T/dir" nobuild)"
check "a directory with one device: out of date" 3 "$r"
r="$(NUMLEAN_TUNING_OPENCL="$T/missing.txt" nobuild)"
check "a missing file: an error" 1 "$r"
grep -q 'does not exist' "$T/out" || { echo "tuning-build: the missing file is not reported"; cat "$T/out"; fail=1; }
check "back to this setting: up to date" 0 "$(nobuild)"
[ "$fail" = 0 ] && echo "tuning-build: ok"
exit "$fail"
