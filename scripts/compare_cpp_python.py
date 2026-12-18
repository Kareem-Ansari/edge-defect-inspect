"""Check that the C++ program and a Python reference give the same detections.

Run from the repo root after building the C++ app:
    python scripts/compare_cpp_python.py                      # the 3 example images
    python scripts/compare_cpp_python.py data/neu-det/images/test   # all 270 test images

The Python side uses OpenCV's built-in NMS, so the hand-written C++ NMS is
checked against an independent implementation. Each image is first saved as a
PNG so both programs read exactly the same pixels (JPEG decoders can differ by
one grey level between OpenCV builds).
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

CONF, IOU = 0.25, 0.45


def python_detect(sess, bgr):
    size = sess.get_inputs()[0].shape[2]
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(cv2.resize(bgr, (size, size)), cv2.COLOR_BGR2RGB)
    x = np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0].T  # rows: cx, cy, w, h, class scores
    scores, cls = out[:, 4:].max(1), out[:, 4:].argmax(1)
    keep = scores > CONF
    boxes, scores, cls = out[keep, :4], scores[keep], cls[keep]
    sx, sy = w / size, h / size
    x1 = np.clip((boxes[:, 0] - boxes[:, 2] / 2) * sx, 0, w)
    y1 = np.clip((boxes[:, 1] - boxes[:, 3] / 2) * sy, 0, h)
    x2 = np.clip((boxes[:, 0] + boxes[:, 2] / 2) * sx, 0, w)
    y2 = np.clip((boxes[:, 1] + boxes[:, 3] / 2) * sy, 0, h)
    xywh = np.stack([x1, y1, x2 - x1, y2 - y1], 1).tolist()
    picked = np.array(cv2.dnn.NMSBoxes(xywh, scores.tolist(), CONF, IOU)).flatten()
    rows = [(int(cls[i]), float(scores[i]), x1[i], y1[i], x2[i], y2[i]) for i in picked]
    return sorted(rows, key=lambda r: -r[1])


def cpp_detect(binary, model, image):
    done = subprocess.run([binary, model, str(image), "--conf", str(CONF), "--iou", str(IOU)],
                          capture_output=True, text=True, check=True)
    rows = []
    for line in done.stdout.splitlines():
        p = line.split()
        rows.append((int(p[0]), float(p[2]), *map(float, p[3:7])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="?", default="web/examples", help="folder of .jpg images")
    ap.add_argument("--binary", default="cpp/build/detect")
    ap.add_argument("--models", nargs="+", default=["models/best_fp32.onnx", "models/best_int8.onnx"])
    ap.add_argument("--score-tol", type=float, default=0.005)
    ap.add_argument("--box-tol", type=float, default=0.5, help="pixels")
    args = ap.parse_args()

    images = sorted(Path(args.images).glob("*.jpg"))
    if not images:
        sys.exit(f"No .jpg images in {args.images}")
    if not Path(args.binary).exists():
        sys.exit(f"{args.binary} not found. Build the C++ app first.")

    all_ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for model in args.models:
            sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
            mismatched, total, max_score, max_box = [], 0, 0.0, 0.0
            for path in images:
                bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                png = Path(tmp) / (path.stem + ".png")
                cv2.imwrite(str(png), bgr)
                py, cpp = python_detect(sess, bgr), cpp_detect(args.binary, model, png)
                total += len(py)
                same = len(py) == len(cpp)
                if same:
                    for a, b in zip(py, cpp):
                        ds = abs(a[1] - b[1])
                        db = max(abs(a[k] - b[k]) for k in range(2, 6))
                        max_score, max_box = max(max_score, ds), max(max_box, db)
                        if a[0] != b[0] or ds > args.score_tol or db > args.box_tol:
                            same = False
                if not same:
                    mismatched.append(path.name)
            ok = not mismatched
            all_ok &= ok
            print(f"{model}: {len(images)} images, {total} detections, "
                  f"{len(images) - len(mismatched)} images match, "
                  f"largest score difference {max_score:.6f}, largest box difference {max_box:.4f} px"
                  f" -> {'MATCH' if ok else 'MISMATCH'}")
            if mismatched:
                print("  differing images:", ", ".join(mismatched[:10]))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
