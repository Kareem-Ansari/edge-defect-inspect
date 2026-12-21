"""INT8 model that TensorRT can build: symmetric signed 8-bit Q/DQ.

Run from the repo root:  python scripts/quantize_int8_trt.py

models/best_int8.onnx (from quantize_int8.py) uses unsigned 8-bit activations with
zero points, which is ONNX Runtime's CPU default. TensorRT only accepts symmetric
signed 8-bit quantization (zero point 0). A symmetric range wastes half of the 256
levels on activations that are almost never negative (after SiLU), so plain
min/max calibration lost 4 mAP50 points (0.766 to 0.725).

Only convolutions are quantized. Quantizing every op also put a per-channel
Q/DQ pair on a scalar constant inside the attention block (model.10), which
TensorRT's ONNX parser rejects. Convolutions are nearly all of the compute.
Biases stay in float: ONNX Runtime stores them as 32-bit integers by default,
and TensorRT only dequantizes 8-bit (and smaller) tensors.

This script tries a small set of settings, all with the same 200 seeded training
images, per-channel weights and the detection head kept in float:
  - calibration: min/max, 99.99th and 99.999th percentile
  - optionally the first convolution also kept in float (it sees raw pixels)
Each candidate is scored on the validation split, the best is kept, and only that
one is scored on the test split, so the test images play no part in the choice.
All candidate scores go to results/int8_trt_search.csv.
"""
import csv
import glob
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics import YOLO

SRC, PRE, OUT = "models/best_fp32.onnx", "models/best_pre.onnx", "models/best_int8_trt.onnx"
TMP = Path("runs/int8_trt_search")
YAML = "data/neu-det/data.yaml"


def load(path, size=320):
    img = cv2.imread(path)[:, :, ::-1]  # BGR to RGB
    img = cv2.resize(img, (size, size)).astype(np.float32) / 255.0
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None])  # 1x3x320x320


class Reader(CalibrationDataReader):
    def __init__(self, paths):
        self.batches = iter({"images": load(p)} for p in paths)

    def get_next(self):
        return next(self.batches, None)


def head_nodes(path):
    """Names of the nodes between the last Conv layers and the model output."""
    graph = onnx.load(path).graph
    producer = {out: node for node in graph.node for out in node.output}
    stack, names = [graph.output[0].name], []
    while stack:
        node = producer.get(stack.pop())
        if node is None or node.op_type == "Conv" or node.name in names:
            continue
        names.append(node.name)
        stack.extend(node.input)
    return names


def score(path, split):
    r = YOLO(str(path), task="detect").val(data=YAML, split=split, imgsz=320, batch=1, device="cpu",
                                          plots=False, verbose=False)
    return round(float(r.box.map50), 3), round(float(r.box.map), 3)


paths = random.Random(0).sample(sorted(glob.glob("data/neu-det/images/train/*.jpg")), 200)
quant_pre_process(SRC, PRE)
head = head_nodes(PRE)
first_conv = next(n.name for n in onnx.load(PRE).graph.node if n.op_type == "Conv")

calibrations = {
    "minmax": (CalibrationMethod.MinMax, {}),
    "percentile_99.99": (CalibrationMethod.Percentile, {"CalibPercentile": 99.99}),
    "percentile_99.999": (CalibrationMethod.Percentile, {"CalibPercentile": 99.999}),
}
TMP.mkdir(parents=True, exist_ok=True)
fp32_val = score(SRC, "val")
print(f"FP32 on validation: mAP50 {fp32_val[0]}, mAP50-95 {fp32_val[1]}")

rows = []
for cal_name, (method, cal_options) in calibrations.items():
    for first_float in (False, True):
        name = f"{cal_name}{'_firstconv_float' if first_float else ''}"
        out = TMP / f"{name}.onnx"
        quantize_static(
            PRE, str(out), Reader(paths),
            quant_format=QuantFormat.QDQ, per_channel=True,
            activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
            calibrate_method=method,
            op_types_to_quantize=["Conv"],
            nodes_to_exclude=head + ([first_conv] if first_float else []),
            extra_options={"ActivationSymmetric": True, "WeightSymmetric": True,
                           "CalibTensorRangeSymmetric": True, "QuantizeBias": False, **cal_options},
        )
        src, dst = onnx.load(SRC), onnx.load(str(out))  # copy class names so Ultralytics can score it
        del dst.metadata_props[:]
        dst.metadata_props.extend(src.metadata_props)
        onnx.save(dst, str(out))
        m50, m5095 = score(out, "val")
        rows.append({"candidate": name, "val_mAP50": m50, "val_mAP50_95": m5095})
        print(f"{name:34s} validation mAP50 {m50:.3f}  mAP50-95 {m5095:.3f}")

best = max(rows, key=lambda r: (r["val_mAP50"], r["val_mAP50_95"]))
shutil.copy(TMP / f"{best['candidate']}.onnx", OUT)
zero_points = [numpy_helper.to_array(t) for t in onnx.load(OUT).graph.initializer if t.name.endswith("zero_point")]
test50, test5095 = score(OUT, "test")
for r in rows:
    r["chosen"] = r is best
    r["test_mAP50"], r["test_mAP50_95"] = (test50, test5095) if r is best else ("", "")
Path("results").mkdir(exist_ok=True)
with open("results/int8_trt_search.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# TensorRT rejects a per-channel Q/DQ whose axis does not exist on its tensor (the earlier parse error)
final = onnx.load(OUT)
rank = {t.name: len(t.dims) for t in final.graph.initializer}
dtype = {t.name: t.data_type for t in final.graph.initializer}
bad = [n.name for n in final.graph.node if n.op_type in ("QuantizeLinear", "DequantizeLinear")
       and n.input[0] in rank
       and (any(a.name == "axis" and a.i >= max(rank[n.input[0]], 1) for a in n.attribute)
            or (n.op_type == "DequantizeLinear" and dtype[n.input[0]] == onnx.TensorProto.INT32))]
print(f"\nChosen on validation: {best['candidate']} -> {OUT}; all zero points 0: "
      f"{all((z == 0).all() for z in zero_points)}; Q/DQ nodes TensorRT would reject: {len(bad)}")
print(f"Test split (270 images): mAP50 {test50:.3f}, mAP50-95 {test5095:.3f} "
      f"(FP32 0.766 / 0.436, ONNX Runtime INT8 0.753 / 0.425)")
print("Wrote results/int8_trt_search.csv")
