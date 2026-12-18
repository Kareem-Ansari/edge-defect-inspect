# Steel surface defect detection: PyTorch to INT8 ONNX to C++ on a Raspberry Pi 5

YOLO11n trained on NEU-DET (six steel surface defect classes), quantized to INT8 with ONNX Runtime, running as a live demo in the browser and as a C++17 program on a Raspberry Pi 5.

**Live demo:** https://huggingface.co/spaces/kareem-ansari/steel-defect-detector

![Demo](results/demo.png)

## Results (test split, 270 images, Apple M4 CPU, ONNX Runtime)

| Model | mAP50 | mAP50-95 | Median latency (ms) | Size (MB) |
|---|---|---|---|---|
| FP32 ONNX | 0.766 | 0.436 | 4.12 | 10.5 |
| INT8 ONNX (static, QDQ, per-channel) | 0.753 | 0.425 | 3.67 | 3.1 |

INT8 is 3.4x smaller and 11% faster on this CPU, for a loss of 1.3 mAP50 points.

Latency: 5 warm-up runs, 30 timed runs, 3 repeats, batch 1, 320 x 320 input; the spread between repeats was 0.15 ms (FP32) and 0.24 ms (INT8). All numbers come from `results/onnx_results.csv`.

![Training curves](results/training_curves.png)

## C++ app and Raspberry Pi 5 benchmark

`cpp/` holds the same detector as a C++17 program: ONNX Runtime runs the model, OpenCV reads and resizes the image, and the box decoding and non-maximum suppression are written by hand. Build and run steps are in [`cpp/README.md`](cpp/README.md).

**It gives the same answers as Python.** On all 270 test images, the C++ program and a Python reference (which uses OpenCV's own NMS) agree on every detection: 572 for FP32 and 564 for INT8, with scores equal to six decimal places and the largest box difference 0.0005 px (`scripts/compare_cpp_python.py`).

**Speed, batch 1, 320 x 320 input:**

| Device | Model | Threads | Inference (ms) | End to end (ms) | Frames per second |
|---|---|---|---|---|---|
| Raspberry Pi 5 | FP32 | 1 | 77.07 | 78.39 | 12.8 |
| Raspberry Pi 5 | INT8 | 1 | 28.71 | 29.98 | 33.4 |
| Raspberry Pi 5 | FP32 | 4 | 33.92 | 35.52 | 28.2 |
| Raspberry Pi 5 | INT8 | 4 | 15.06 | 16.47 | 60.7 |
| MacBook M4 | FP32 | 1 | 5.43 | 5.46 | 183.2 |
| MacBook M4 | INT8 | 1 | 7.33 | 7.42 | 134.8 |
| MacBook M4 | FP32 | 4 | 4.27 | 4.10 | 243.6 |
| MacBook M4 | INT8 | 4 | 3.58 | 3.71 | 269.4 |

"Inference" is the model alone. "End to end" adds resizing the image, decoding the boxes and NMS, starting from an image already in memory. Same protocol as above: 5 warm-up runs, 30 timed runs, 3 repeats, median of the three medians; the spread between repeats was at most 0.27 ms. Numbers are in `results/cpp_bench.csv`.

What the table shows:

- **On the Pi, INT8 pays off.** It is 2.7x faster than FP32 on one thread and 2.2x faster on four, and reaches 60 frames per second end to end.
- **On the M4, it depends on the thread count.** INT8 is 1.2x faster on four threads but 1.35x slower on one. I have not profiled why. The lesson is to benchmark on the target device and not assume that 8-bit is faster.
- **INT8 results are not bit-identical across CPUs.** On the patches example, the Pi and the M4 give the same scores but two box edges differ by about 1 px. C++ and Python on the same machine agree exactly, as above.

## How it works

```
NEU-DET (VOC XML)  ->  YOLO labels  ->  YOLO11n in PyTorch  ->  ONNX FP32  ->  ONNX INT8  ->  browser (ONNX Runtime Web)
```

- **Data:** converted NEU-DET's VOC XML boxes to YOLO format with a fixed, seeded 70/15/15 split by image (`scripts/prepare_neu_det.py`). The test images are never used for training or calibration.
- **Training:** YOLO11n at 320 px, 60 epochs, on an Apple M4 (MPS). About 15 minutes.
- **Quantization:** static INT8 with ONNX Runtime, calibrated on 200 training images (`scripts/quantize_int8.py`).
- **Evaluation:** scored and timed FP32 against INT8 on the test split (`scripts/eval_onnx.py`).
- **C++ app:** the same pipeline in C++17 with ONNX Runtime and OpenCV, with unit tests for IoU, NMS and decoding, checked against Python and benchmarked on a Raspberry Pi 5 (`cpp/`).
- **Demo:** a static page that runs the INT8 model in the visitor's browser with ONNX Runtime Web. I wrote the preprocessing, box decoding and NMS myself in JavaScript (`web/index.html`). `space/app.py` is the same demo in Python (Gradio) for running locally.

## The bug worth knowing about

My first INT8 model detected nothing at all. The model's output tensor holds box coordinates (0 to 320) and class scores (0 to 1) side by side. With a single 8-bit scale for the whole tensor, one step is about 1.25, so every class score rounded to 0. The fix was to leave the last 16 nodes of the detection head (everything after its final convolutions) in float and quantize the rest. The model stayed at 3.1 MB and the accuracy loss dropped to 1.3 mAP50 points.

## Limitations

- **Weak classes:** crazing and rolled-in scale are the hardest classes: 0.39 and 0.57 mAP50 on the validation split, against 0.93 for patches and scratches. Both are faint, low-contrast textures without clear edges. The crazing example in the demo often shows no detection at the default threshold for this reason.
- **Benchmark conditions:** the Pi was timed on one image in memory, without a camera in the loop, and I did not log its temperature or check for throttling during the runs.
- **Stretch, not letterbox:** the C++ app and the demos stretch the image to 320 x 320. NEU-DET images are square, so nothing is distorted here, but other image shapes would need letterboxing.
- **Small test set:** NEU-DET is small (1,800 images, 200 x 200), and these results are from one training run with one seed.

## Run it yourself

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install ultralytics onnx onnxruntime onnxslim opencv-python-headless pillow gradio
# download NEU-DET from Kaggle and unzip it under data/raw/
python scripts/prepare_neu_det.py
yolo detect train data=data/neu-det/data.yaml model=yolo11n.pt imgsz=320 epochs=60 batch=32 device=mps workers=4 patience=20 seed=0 project=runs name=y11n_320
R=runs/detect/runs/y11n_320   # where Ultralytics 8.4 saved the run; check the last line of the training output
yolo export model=$R/weights/best.pt format=onnx imgsz=320 opset=13 simplify=True
cp $R/weights/best.onnx models/best_fp32.onnx
python scripts/quantize_int8.py
python scripts/eval_onnx.py
```

To open the demo locally: `cd web && python -m http.server 8000`, then visit http://localhost:8000.

## Next

TensorRT on a T4, and a live camera loop on the Pi.

## Environment

Apple M4, macOS, Python 3.12, PyTorch 2.15.0, Ultralytics 8.4.239, ONNX opset 13, ONNX Runtime Web 1.31.1 for the demo.

C++ app: ONNX Runtime 1.29.0 on both machines. Mac: AppleClang 21, OpenCV 5.1. Raspberry Pi 5: 64-bit Raspberry Pi OS (Debian 13), GCC 14.2, OpenCV 4.10.

## Dataset and license

NEU-DET: K. Song and Y. Yan, Applied Surface Science, 2013; boxes from Y. He et al., IEEE Transactions on Instrumentation and Measurement, 2020.

Ultralytics is AGPL-3.0, and this repo uses the same license.
