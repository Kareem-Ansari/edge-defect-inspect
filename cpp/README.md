# C++ inference app

The same detector as the Python demo, as a C++17 program: ONNX Runtime runs the
model, OpenCV reads and resizes the image, and the box decoding and
non-maximum suppression are written by hand in `src/`.

| File | What it does |
|---|---|
| `src/detector.cpp` | Loads the model, prepares the image, runs it, decodes the output |
| `src/nms.cpp` | Intersection over union and non-maximum suppression |
| `src/detect_main.cpp` | `detect`: prints the detections for one image, can save an annotated copy |
| `src/bench_main.cpp` | `bench`: times the model alone and the full per-image pipeline |
| `tests/test_core.cpp` | Unit tests for IoU, NMS and decoding (no model needed) |

## Build

Needs CMake, a C++17 compiler and OpenCV.

- macOS: `brew install cmake opencv`
- Raspberry Pi OS or Ubuntu: `sudo apt install -y cmake g++ libopencv-dev`

Then, from the repo root:

```bash
bash scripts/build_cpp.sh
```

This downloads the official ONNX Runtime release for the machine (1.29.0) into
`cpp/third_party/`, builds into `cpp/build/`, and runs the unit tests.

## Run

```bash
./cpp/build/detect models/best_int8.onnx web/examples/patches.jpg --out patches_out.jpg
./cpp/build/bench  models/best_int8.onnx --image web/examples/patches.jpg --threads 4
```

## Check it against Python

```bash
python scripts/compare_cpp_python.py                          # 3 example images
python scripts/compare_cpp_python.py data/neu-det/images/test # full test split
```

The Python side uses OpenCV's own NMS, so the hand-written NMS is compared
with an independent implementation.
