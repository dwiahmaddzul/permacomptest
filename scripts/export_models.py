#!/usr/bin/env python3
"""Export the vision models used by PermaCompTest to ONNX.

Run from the repository root:

    pip install ultralytics onnx onnxslim onnxruntime
    python3 scripts/export_models.py

The .pt weights are downloaded by Ultralytics from its GitHub release assets.
Output files land in models/ together with a JSON file of class names.

Model weights are released by Ultralytics under AGPL-3.0 (see models/README.md).
"""
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models"
OUT.mkdir(exist_ok=True)
WORK = ROOT / ".export-tmp"
WORK.mkdir(exist_ok=True)

# name, weights, export kwargs
JOBS = [
    # Detection, NMS-free end-to-end head, dynamic input size (we run 320 and 640)
    ("yolo26n", "yolo26n.pt", dict(imgsz=640, dynamic=True, simplify=True)),
    # Detection, classic head (needs NMS in JS), dynamic input size
    ("yolo11n", "yolo11n.pt", dict(imgsz=640, dynamic=True, simplify=True)),
    # ImageNet classification at 224
    ("yolo26n-cls", "yolo26n-cls.pt", dict(imgsz=224, dynamic=False, simplify=True)),
    # Pose (17 COCO keypoints) and instance segmentation, dynamic input size
    ("yolo26n-pose", "yolo26n-pose.pt", dict(imgsz=640, dynamic=True, simplify=True)),
    ("yolo26n-seg", "yolo26n-seg.pt", dict(imgsz=640, dynamic=True, simplify=True)),
]

for name, weights, kw in JOBS:
    src = WORK / weights
    model = YOLO(str(src) if src.exists() else weights)
    f = model.export(format="onnx", **kw)
    dst = OUT / f"{name}.onnx"
    shutil.copy(f, dst)
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    labels = [names[i] for i in sorted(names)]
    (OUT / f"{name}.labels.json").write_text(json.dumps(labels, ensure_ascii=False))
    print(f"[ok] {dst.relative_to(ROOT)}  {dst.stat().st_size / 1e6:.2f} MB  {len(labels)} classes")
