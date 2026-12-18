#!/usr/bin/env bash
# Downloads ONNX Runtime if needed, builds the C++ app and runs its unit tests.
# Run from the repo root:  bash scripts/build_cpp.sh
set -euo pipefail
bash scripts/get_onnxruntime.sh
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
ctest --test-dir cpp/build --output-on-failure
