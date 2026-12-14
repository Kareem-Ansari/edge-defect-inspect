# Steel surface defect detection: PyTorch to INT8 ONNX

YOLO11n trained on NEU-DET (six steel surface defect classes), quantized to INT8 with ONNX Runtime, and served as a live demo.

**Live demo:** https://huggingface.co/spaces/YOUR-HF-USERNAME/steel-defect-detector

![Demo](results/demo.png)

## Results (test split, 270 images, Apple M4 CPU, ONNX Runtime)

| Model | mAP50 | mAP50-95 | Median latency (ms) | Size (MB) |
|---|---|---|---|---|
| FP32 ONNX | | | | |
| INT8 ONNX (static, QDQ, per-channel) | | | | |

Latency: 5 warm-up runs, 30 timed runs, 3 repeats, batch 1, 320 x 320 input.

![Training curves](results/training_curves.png)

## What I did

- Converted NEU-DET's VOC XML boxes to YOLO format with a fixed 70/15/15 split (`scripts/prepare_neu_det.py`).
- Trained YOLO11n at 320 px on an Apple M4 (MPS), 60 epochs.
- Static INT8 quantization calibrated on 200 training images (`scripts/quantize_int8.py`).
- Scored and timed FP32 against INT8 (`scripts/eval_onnx.py`).
- Wrote the demo's box decoding from the raw model output myself (`space/app.py`); my own NMS comes in the C++ version.

## Reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install ultralytics onnx onnxruntime onnxslim opencv-python-headless pillow gradio huggingface_hub
# download NEU-DET from Kaggle and unzip it under data/raw/
python scripts/prepare_neu_det.py
yolo detect train data=data/neu-det/data.yaml model=yolo11n.pt imgsz=320 epochs=60 batch=32 device=mps workers=4 patience=20 seed=0 project=runs name=y11n_320
yolo export model=runs/y11n_320/weights/best.pt format=onnx imgsz=320 opset=13 simplify=True
cp runs/y11n_320/weights/best.onnx models/best_fp32.onnx
python scripts/quantize_int8.py
python scripts/eval_onnx.py
```

## Next

C++17 ONNX Runtime app on a Raspberry Pi 5 with FP32 and INT8 benchmarks, then TensorRT on a T4.

## Dataset and license

NEU-DET: K. Song and Y. Yan, Applied Surface Science, 2013; boxes from Y. He et al., IEEE Transactions on Instrumentation and Measurement, 2020.

Ultralytics is AGPL-3.0, and this repo uses the same license.
