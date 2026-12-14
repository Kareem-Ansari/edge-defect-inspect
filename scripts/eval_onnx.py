"""Score FP32 and INT8 ONNX models on the test split and time them on the CPU.

Run from the repo root:  python scripts/eval_onnx.py
Timing protocol: 5 warm-up runs, 30 timed runs, 3 repeats, median and spread.
"""
import csv
import os
import statistics
import time

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

DATA = "data/neu-det/data.yaml"
MODELS = {"FP32": "models/best_fp32.onnx", "INT8": "models/best_int8.onnx"}


def latency_ms(path, warmup=5, runs=30, repeats=3):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    x = np.random.rand(1, 3, 320, 320).astype(np.float32)
    medians = []
    for _ in range(repeats):
        for _ in range(warmup):
            sess.run(None, {"images": x})
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            sess.run(None, {"images": x})
            times.append((time.perf_counter() - start) * 1000)
        medians.append(statistics.median(times))
    return statistics.median(medians), max(medians) - min(medians)


rows = []
for name, path in MODELS.items():
    m = YOLO(path, task="detect").val(data=DATA, imgsz=320, split="test", batch=1, device="cpu", verbose=False)
    med, spread = latency_ms(path)
    rows.append({
        "model": name,
        "mAP50": round(m.box.map50, 3),
        "mAP50-95": round(m.box.map, 3),
        "median_ms": round(med, 2),
        "spread_ms": round(spread, 2),
        "size_MB": round(os.path.getsize(path) / 1e6, 1),
    })
    print(rows[-1])

os.makedirs("results", exist_ok=True)
with open("results/onnx_results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print("Wrote results/onnx_results.csv")
