#!/usr/bin/env bash
# Benchmarks both models at 1 thread and at 4 threads and adds the rows to
# results/cpp_bench.csv. Close other apps first, and plug the machine in.
# Run from the repo root:  bash scripts/bench_cpp.sh "Raspberry Pi 5"
set -euo pipefail
DEVICE="${1:?Give the device name in quotes, for example: bash scripts/bench_cpp.sh \"Raspberry Pi 5\"}"
for MODEL in models/best_fp32.onnx models/best_int8.onnx; do
  for THREADS in 1 4; do
    ./cpp/build/bench "$MODEL" --image web/examples/patches.jpg --threads "$THREADS" \
      --device "$DEVICE" --csv results/cpp_bench.csv
    echo
  done
done
