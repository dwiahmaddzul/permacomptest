# Vision models

| File | Task | Input | Fused GFLOPs | Size |
|---|---|---|---|---|
| `yolo26n.onnx` | detection, 80 COCO classes | dynamic, tested at 320 and 640 | 1.35 at 320, 5.48 at 640 | 10.8 MB |
| `yolo11n.onnx` | detection, 80 COCO classes | dynamic, tested at 320 and 640 | 1.62 at 320, 6.54 at 640 | 11.5 MB |
| `yolo26n-cls.onnx` | classification, 1000 ImageNet classes | 224 | 0.39 | 11.3 MB |
| `yolo26n-pose.onnx` | pose, 17 COCO keypoints | dynamic, tested at 320 and 640 | 1.87 at 320, 7.57 at 640 | 12.7 MB |
| `yolo26n-seg.onnx` | instance segmentation, 80 COCO classes | dynamic, tested at 320 and 640 | 2.29 at 320, 9.25 at 640 | 12.0 MB |

Exported from the official Ultralytics weights with `scripts/export_models.py`
(ultralytics 8.4.224, ONNX opset 18, simplified with onnxslim, FP32). Both
detectors output `[1, 84, N]`: box centre, width, height, then 80 class scores;
the page applies the confidence threshold (0.25) and per-class NMS (IoU 0.45).
The classifier outputs softmax probabilities. The pose model outputs `[1, 56, N]`
(box, person score, then 17 keypoints as x, y, visibility); the segmentation
model outputs `[1, 116, N]` (box, 80 class scores, 32 mask coefficients) plus
prototypes `[1, 32, H/4, W/4]`, and the page builds each mask inside its box.

GFLOPs were measured with `ultralytics.utils.torch_utils.get_flops` on the fused
models and are used for the "estimates for other models" table.

Licence: AGPL-3.0 (Ultralytics). See `../THIRD_PARTY_NOTICES.md`.

# int8 versions (for /optimize)

| File | From | Size |
|---|---|---|
| `yolo26n-int8.onnx` | `yolo26n.onnx` | 4.3 MB |
| `efficientat-mn04-int8.onnx` | `efficientat-mn04.onnx` | 2.4 MB |

Made with `scripts/quantize_models.py` (ONNX Runtime static quantization, QDQ,
int8 weights per channel, uint8 activations, percentile calibration).
`variants.json` records what was quantized, the calibration data and the
accuracy on held-out data. YOLO26n was calibrated on coco128 images 1 to 64
(COCO, via Ultralytics) and scored on images 65 to 128; EfficientAT mn04 was
calibrated on 100 ESC-50 clips (K. J. Piczak, 2015, CC BY-NC 3.0) and compared
on 100 others. The images and clips are only read when making the files and are
not part of this repository. The int8 files keep the licence of the model they
come from.

# Sound models

| File | Task | Input | Parameters | AudioSet mAP | Size |
|---|---|---|---|---|---|
| `efficientat-mn04.onnx` | audio tagging, 527 AudioSet classes | raw mono audio at 32 kHz, any length | 0.98 M | 43.2 | 4.3 MB |
| `efficientat-mn10.onnx` | audio tagging, 527 AudioSet classes | raw mono audio at 32 kHz, any length | 4.88 M | 47.1 | 19.8 MB |

Exported from the EfficientAT release weights (`mn04_as`, `mn10_as`) with
`scripts/export_audio_model.py` (FP32, ONNX). The log-mel front-end is part of
the graph: pre-emphasis, STFT (window 800, hop 320, n_fft 1024), 128 Kaldi mel
bands up to 15 kHz, log and the EfficientAT normalisation. The output is a
sigmoid probability per class; `audioset.labels.json` holds the class names in
model order. Parameter counts and mAP are from the EfficientAT README.

Licences: EfficientAT weights and code MIT; AudioSet class names CC BY-SA 4.0.
