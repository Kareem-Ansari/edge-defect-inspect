# Learnings

Two lines a day: what broke and how I fixed it.

## Dec 14

- My first push was rejected: I committed before `.gitignore` existed, so Git tried to upload the whole `.venv` (396 MB, with a 402 MB PyTorch library over GitHub's 100 MB limit). Fixed by adding `.gitignore`, deleting `.git` and starting the history again. Lesson: add `.gitignore` before the first commit.
- Ultralytics 8.4 saved the run to `runs/detect/runs/y11n_320`, not `runs/y11n_320`, so my val and export commands failed with FileNotFoundError. Lesson: read the "Results saved to" line instead of assuming the path.
- The INT8 model detected nothing. The output tensor mixes box coordinates (0 to 320) with class scores (0 to 1); one 8-bit scale for both gives a step of about 1.25, so all scores rounded to 0. Fixed by keeping the last 16 head nodes in float (`nodes_to_exclude`). INT8 then lost only 1.3 mAP50 points.
- Hugging Face now charges for Gradio and Docker Spaces. Moved the demo to a free Static Space that runs the model in the browser with ONNX Runtime Web, with my own decoding and NMS in JavaScript.
