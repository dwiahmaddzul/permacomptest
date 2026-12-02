# Third-party notices

PermaCompTest's own code is MIT licensed (see `LICENSE`). The files below come
from other projects and keep their own licences.

## Bundled in this repository

| Path | Project | Version | Licence |
|---|---|---|---|
| `vendor/ort/` | [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), Microsoft | 1.31.1 | MIT (`vendor/ort/LICENSE`) |
| `vendor/wllama/`, `vendor/wllama-compat/` | [wllama](https://github.com/ngxson/wllama), Xuan-Son Nguyen; includes [llama.cpp](https://github.com/ggml-org/llama.cpp) (ggml authors) | 4.0.0 (libllama b12637) | MIT (`vendor/wllama/LICENSE`) |
| `vendor/wasm-feature-detect/` | [wasm-feature-detect](https://github.com/GoogleChromeLabs/wasm-feature-detect), Google Chrome Labs | 1.10.1 | Apache-2.0 (`vendor/wasm-feature-detect/LICENSE`) |
| `models/yolo26n.onnx`, `models/yolo26n-int8.onnx`, `models/yolo26n-cls.onnx`, `models/yolo26n-pose.onnx`, `models/yolo26n-seg.onnx`, `models/yolo11n.onnx` and their `.labels.json` | [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) weights, exported to ONNX with `scripts/export_models.py` | ultralytics 8.4.224 | AGPL-3.0 |
| `models/efficientat-mn04.onnx`, `models/efficientat-mn04-int8.onnx`, `models/efficientat-mn10.onnx` | [EfficientAT](https://github.com/fschmid56/EfficientAT) pre-trained AudioSet taggers (mn04_as, mn10_as) by Florian Schmid, exported with `scripts/export_audio_model.py`, which contains a trimmed copy of the EfficientAT network code | release weights | MIT, Copyright (c) 2022 Florian Schmid |
| `models/audioset.labels.json` | Class names of the [AudioSet ontology](https://github.com/audioset/ontology), Google Inc. | | CC BY-SA 4.0 |
| `assets/bus.jpg` | Sample image from the [Ultralytics repository](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/assets) | | AGPL-3.0 |

The Ultralytics weights and sample image are AGPL-3.0. They are separate files
used as data by this site, and their complete source is the Ultralytics
repository linked above. If you need a deployment without AGPL-3.0 files,
replace `models/` and `assets/bus.jpg` with permissively licensed equivalents.

The int8 files were made with `scripts/quantize_models.py`. Their activation
ranges were calibrated on coco128 images ([COCO](https://cocodataset.org),
packaged by Ultralytics) and on clips from
[ESC-50](https://github.com/karolpiczak/ESC-50) (K. J. Piczak, 2015,
CC BY-NC 3.0); neither the images nor the clips are stored here.

## Downloaded at run time (not stored in this repository)

The language-model and image-to-text tests fetch GGUF files from Hugging Face
directly into the visitor's browser. Each model has its own licence:

| Model | File source | Licence |
|---|---|---|
| SmolLM2 135M Instruct (Q8_0) | [bartowski/SmolLM2-135M-Instruct-GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF), original by Hugging Face | Apache-2.0 |
| LFM2 350M (Q4_K_M) | [LiquidAI/LFM2-350M-GGUF](https://huggingface.co/LiquidAI/LFM2-350M-GGUF) | LFM Open License v1.0 |
| Qwen2.5 0.5B Instruct (Q4_K_M) | [Qwen/Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) | Apache-2.0 |
| LFM2.5 1.2B Instruct (Q4_K_M) | [LiquidAI/LFM2.5-1.2B-Instruct-GGUF](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF) | LFM Open License v1.0 |
| SmolVLM 256M Instruct (Q8_0 model and projector) | [ggml-org/SmolVLM-256M-Instruct-GGUF](https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF), original by Hugging Face | Apache-2.0 |

## Ideas borrowed

`coi.js` and `sw.js` follow the approach of
[coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker) by Guido
Zuidhof (MIT): a service worker adds COOP/COEP headers so a static host can
serve a cross-origin isolated page. The code here is a separate implementation
that also caches the app for offline use.
