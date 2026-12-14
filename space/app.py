import cv2
import gradio as gr
import numpy as np
import onnxruntime as ort

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches"]
SIZE = 320
sess = ort.InferenceSession("best_int8.onnx", providers=["CPUExecutionProvider"])


def detect(image, conf=0.25, iou=0.45):
    if image is None:
        return None, "Upload an image."
    h, w = image.shape[:2]  # Gradio passes RGB
    x = cv2.resize(image, (SIZE, SIZE)).astype(np.float32) / 255.0
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    out = sess.run(None, {"images": x})[0][0].T  # rows of cx, cy, w, h, then 6 class scores
    scores, cls = out[:, 4:].max(1), out[:, 4:].argmax(1)
    keep = scores > conf
    boxes, scores, cls = out[keep, :4], scores[keep], cls[keep]
    sx, sy = w / SIZE, h / SIZE
    xywh = [[(cx - bw / 2) * sx, (cy - bh / 2) * sy, bw * sx, bh * sy] for cx, cy, bw, bh in boxes]
    picked = cv2.dnn.NMSBoxes(xywh, scores.tolist(), conf, iou)
    img, found = image.copy(), []
    for i in np.array(picked).flatten():
        x0, y0, bw, bh = map(int, xywh[i])
        label = f"{CLASSES[cls[i]]} {scores[i]:.2f}"
        cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (255, 0, 0), 2)
        cv2.putText(img, label, (x0, max(y0 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        found.append(label)
    return img, "\n".join(found) or "No defects above the threshold."


demo = gr.Interface(
    fn=detect,
    inputs=[
        gr.Image(type="numpy", label="Steel surface image"),
        gr.Slider(0.05, 0.9, value=0.25, label="Confidence threshold"),
        gr.Slider(0.1, 0.9, value=0.45, label="NMS IoU threshold"),
    ],
    outputs=[gr.Image(label="Detections"), gr.Textbox(label="Found")],
    examples=[[f"examples/{n}.jpg", 0.25, 0.45] for n in ("crazing", "patches", "scratches")],
    title="Steel surface defect detector (YOLO11n, INT8 ONNX)",
    description="Trained on NEU-DET in PyTorch, quantized to INT8 with ONNX Runtime, running on a free CPU.",
)

demo.launch()
