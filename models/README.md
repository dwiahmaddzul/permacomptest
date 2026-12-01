# Vision models

| File | Task | Input | Fused GFLOPs | Size |
|---|---|---|---|---|
| `yolo26n.onnx` | detection, 80 COCO classes | dynamic, tested at 320 and 640 | 1.35 at 320, 5.48 at 640 | 10.8 MB |
| `yolo11n.onnx` | detection, 80 COCO classes | dynamic, tested at 320 and 640 | 1.62 at 320, 6.54 at 640 | 11.5 MB |
| `yolo26n-cls.onnx` | classification, 1000 ImageNet classes | 224 | 0.39 | 11.3 MB |

Exported from the official Ultralytics weights with `scripts/export_models.py`
(ultralytics 8.4.224, ONNX opset 18, simplified with onnxslim, FP32). Both
detectors output `[1, 84, N]`: box centre, width, height, then 80 class scores;
the page applies the confidence threshold (0.25) and per-class NMS (IoU 0.45).
The classifier outputs softmax probabilities.

GFLOPs were measured with `ultralytics.utils.torch_utils.get_flops` on the fused
models and are used for the "estimates for other models" table.

Licence: AGPL-3.0 (Ultralytics). See `../THIRD_PARTY_NOTICES.md`.
