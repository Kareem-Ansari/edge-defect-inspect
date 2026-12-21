# Steel surface defect detection: PyTorch to INT8 ONNX, C++ on a Raspberry Pi 5, TensorRT on a T4

YOLO11n trained on NEU-DET (six steel surface defect classes), quantized to INT8 with ONNX Runtime, running as a live demo in the browser and as a C++17 program on a Raspberry Pi 5, and benchmarked with TensorRT FP32, FP16 and INT8 on an NVIDIA T4 GPU.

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

## TensorRT on an NVIDIA T4

`notebooks/tensorrt_t4_kaggle.ipynb` runs on a free Kaggle T4 GPU. It rebuilds the published split from the raw NEU-DET download and stops unless the FP32 model scores the published 0.766. It then builds TensorRT engines from `models/best_fp32.onnx` and `models/best_int8_trt.onnx`, scores every model on the same 270 test images with the same scorer, and times the GPU.

| Runtime on the T4 | mAP50 | mAP50-95 | Median (ms) | 95th pct (ms) | Against ONNX Runtime | Size (MB) | Build time (s) |
|---|---|---|---|---|---|---|---|
| ONNX Runtime 1.32, CUDA, FP32 | 0.766 | 0.435 | 2.90 | 3.05 | 1.0x | 10.5 | |
| TensorRT 10.16, FP32 | 0.766 | 0.435 | 1.83 | 1.85 | 1.6x | 12.0 | 60 |
| TensorRT 10.16, FP16 | 0.765 | 0.434 | 1.11 | 1.18 | 2.6x | 7.4 | 254 |
| TensorRT 10.16, INT8 | 0.751 | 0.422 | 1.22 | 1.38 | 2.4x | 4.9 | 176 |

Latency is the model alone at batch 1, 320 x 320, with the input already on the GPU: 50 warm-up runs, then 1,000 timed runs with a synchronize after each, repeated 3 times. The repeat medians were within 0.03 ms of each other. Image loading, box decoding and NMS are not included. Numbers are in `results/tensorrt_t4.csv` and versions in `results/tensorrt_t4_environment.json` (CUDA 13.0, driver 580).

What the table shows:

- **TensorRT FP32 is 1.6x faster than ONNX Runtime on the same GPU, with identical scores.** Same math; TensorRT fuses layers and picks kernels for this GPU while it builds the engine.
- **FP16 is 2.6x faster and loses nothing measurable** (0.001 mAP50).
- **INT8 is not faster than FP16 here, and it costs 1.5 mAP50 points.** YOLO11n at 320 x 320 and batch 1 is too small to keep the T4 busy, so lower precision has little left to speed up, while INT8 adds conversions where quantized and float layers meet. For this model on this GPU, FP16 is the right choice. On the Raspberry Pi 5 CPU it is the other way round: INT8 is 2.2x faster than FP32.
- **Engines are built for one GPU and one TensorRT version**, taking 1 to 4 minutes each, so they are built on the target machine and not committed.

### A second INT8 model, for TensorRT

`models/best_int8.onnx` stores activations as unsigned 8-bit numbers with zero points, ONNX Runtime's CPU default. TensorRT only accepts symmetric signed 8-bit. `scripts/quantize_int8_trt.py` makes `models/best_int8_trt.onnx` from the same FP32 model and the same 200 calibration images. It tries six calibration settings, picks one on the validation split, and scores only that one on the test split, so the test images play no part in the choice (`results/int8_trt_search.csv`). The winner clips each activation range at its 99.99th percentile and keeps the first convolution, the detection head and all biases in float: 0.745 mAP50 on the test split, against 0.766 for FP32 and 0.753 for the unsigned INT8 model.

TensorRT's ONNX parser rejected the first three attempts, each for a different reason:

1. Unsigned activations with zero points: fixed by symmetric signed quantization.
2. A per-channel scale on a single-number constant inside the attention block: fixed by quantizing only convolutions.
3. 32-bit integer biases: fixed by leaving biases in float.

The script now checks its own output for the second and third problems before anything reaches a GPU.

### The same INT8 file on an Intel CPU

On Kaggle's Intel Xeon CPU, the original `best_int8.onnx` scores 0.570 mAP50 on the same 270 images where it scores 0.753 on Apple and Arm CPUs. The FP32 model and the symmetric INT8 model (0.746) are unaffected. The likely cause is a known limitation of ONNX Runtime's unsigned-times-signed 8-bit path on x86 CPUs without VNNI instructions, where intermediate sums can saturate. I have not confirmed it. The lesson is the same as on the M4: validate a quantized model on the hardware it will run on.

## How it works

```
NEU-DET (VOC XML)  ->  YOLO labels  ->  YOLO11n in PyTorch  ->  ONNX FP32  ->  ONNX INT8  ->  browser (ONNX Runtime Web)
```

- **Data:** converted NEU-DET's VOC XML boxes to YOLO format with a fixed, seeded 70/15/15 split by image (`scripts/prepare_neu_det.py`). The test images are never used for training or calibration.
- **Training:** YOLO11n at 320 px, 60 epochs, on an Apple M4 (MPS). About 15 minutes.
- **Quantization:** static INT8 with ONNX Runtime, calibrated on 200 training images (`scripts/quantize_int8.py`).
- **Evaluation:** scored and timed FP32 against INT8 on the test split (`scripts/eval_onnx.py`).
- **C++ app:** the same pipeline in C++17 with ONNX Runtime and OpenCV, with unit tests for IoU, NMS and decoding, checked against Python and benchmarked on a Raspberry Pi 5 (`cpp/`).
- **TensorRT:** engines built from the ONNX models on a Kaggle T4, scored and timed against ONNX Runtime on the same GPU (`notebooks/tensorrt_t4_kaggle.ipynb`, `scripts/quantize_int8_trt.py`).
- **Demo:** a static page that runs the INT8 model in the visitor's browser with ONNX Runtime Web. I wrote the preprocessing, box decoding and NMS myself in JavaScript (`web/index.html`). `space/app.py` is the same demo in Python (Gradio) for running locally.

## The bug worth knowing about

My first INT8 model detected nothing at all. The model's output tensor holds box coordinates (0 to 320) and class scores (0 to 1) side by side. With a single 8-bit scale for the whole tensor, one step is about 1.25, so every class score rounded to 0. The fix was to leave the last 16 nodes of the detection head (everything after its final convolutions) in float and quantize the rest. The model stayed at 3.1 MB and the accuracy loss dropped to 1.3 mAP50 points.

## Limitations

- **Weak classes:** crazing and rolled-in scale are the hardest classes: 0.39 and 0.57 mAP50 on the validation split, against 0.93 for patches and scratches. Both are faint, low-contrast textures without clear edges. The crazing example in the demo often shows no detection at the default threshold for this reason.
- **Benchmark conditions:** the Pi was timed on one image in memory, without a camera in the loop, and I did not log its temperature or check for throttling during the runs.
- **Stretch, not letterbox:** the C++ app and the demos stretch the image to 320 x 320. NEU-DET images are square, so nothing is distorted here, but other image shapes would need letterboxing.
- **GPU timings are the model alone** and come from one Kaggle T4 session; GPU clocks on shared cloud machines can vary between sessions.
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

A live camera pipeline built on this C++ code (threaded capture, detection and tracking) is in [realtime-tracking-cpp](https://github.com/Kareem-Ansari/realtime-tracking-cpp).

## Environment

Apple M4, macOS, Python 3.12, PyTorch 2.15.0, Ultralytics 8.4.239, ONNX opset 13, ONNX Runtime Web 1.31.1 for the demo.

C++ app: ONNX Runtime 1.29.0 on both machines, also checked against ONNX Runtime 1.32.0 on an Apple M6: the same 572 and 564 detections on all 270 test images. Mac: AppleClang 21, OpenCV 5.1. Raspberry Pi 5: 64-bit Raspberry Pi OS (Debian 13), GCC 14.2, OpenCV 4.10.

TensorRT: Kaggle notebook on an NVIDIA Tesla T4, TensorRT 10.16.1, CUDA 13.0, ONNX Runtime 1.32.0 (CUDA), Ultralytics 8.4.251. The TensorRT INT8 model was made on an Apple M6 with ONNX Runtime 1.32.0.

## Dataset and license

NEU-DET: K. Song and Y. Yan, Applied Surface Science, 2013; boxes from Y. He et al., IEEE Transactions on Instrumentation and Measurement, 2020.

Ultralytics is AGPL-3.0, and this repo uses the same license.
