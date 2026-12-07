#!/bin/sh
# Copyright (c) 2026 NumLeanOpenCL contributors. All rights reserved.
# Released under Apache 2.0 license as described in the file LICENSE.
# Builds the cuBLAS reference harness outside lake. CUDA_HOME: the CUDA toolkit (headers in `include`, libraries in
# `lib64`); default `/usr/local/cuda`.
set -e
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
cd "$(dirname "$0")"
cc -O2 -Wall -I"$CUDA_HOME/include" -o cublas_bench cublas_bench.c \
  -L"$CUDA_HOME/lib64" -Wl,-rpath,"$CUDA_HOME/lib64" -lcublas -lcudart
echo "built $(pwd)/cublas_bench"
