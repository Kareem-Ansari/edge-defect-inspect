"""Static INT8 quantization of the FP32 ONNX model with ONNX Runtime.

Run from the repo root:  python scripts/quantize_int8.py
Calibrates on 200 random training images, preprocessed like training
(RGB, resized to 320, scaled to 0..1).

The last layers of the detection head stay in float. The output tensor holds
box coordinates (0..320) and class scores (0..1) side by side; with one 8-bit
scale for both, each step is about 1.25, so every score rounds to 0 and the
model detects nothing.
"""
import glob
import random

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process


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


paths = random.Random(0).sample(sorted(glob.glob("data/neu-det/images/train/*.jpg")), 200)

quant_pre_process("models/best_fp32.onnx", "models/best_pre.onnx")
keep_float = head_nodes("models/best_pre.onnx")
print(f"Keeping {len(keep_float)} head nodes in float")
quantize_static(
    "models/best_pre.onnx",
    "models/best_int8.onnx",
    Reader(paths),
    quant_format=QuantFormat.QDQ,
    per_channel=True,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    nodes_to_exclude=keep_float,
)

# Copy the class names from the FP32 file so Ultralytics can score the INT8 model too
src, dst = onnx.load("models/best_fp32.onnx"), onnx.load("models/best_int8.onnx")
del dst.metadata_props[:]
dst.metadata_props.extend(src.metadata_props)
onnx.save(dst, "models/best_int8.onnx")
print("Saved models/best_int8.onnx")
