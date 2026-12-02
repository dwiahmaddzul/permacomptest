#!/usr/bin/env python3
"""Make int8 variants of YOLO26n and EfficientAT mn04 for the /optimize page,
and measure what quantization costs, before any phone runs them.

Static quantization in QDQ form: int8 weights per output channel, uint8
activations, with activation ranges from calibration data (99.999th percentile,
so a few extreme values do not stretch the scale). Only layers that tolerate
it are quantized. The choices below were picked by trying several on held-out
data (see README, "Optimise the model"):

  YOLO26n            Conv and MatMul layers, except the first convolution and
                     the detection head (/model.23/). Calibrated at 320 px, the
                     live-camera size, on coco128 images 1-64; images 65-128
                     are scored against their labels (mAP) at 320 and 640 px.
  EfficientAT mn04   the 1x1 (pointwise) convolutions and the classifier. The
                     log-mel front-end, the first convolution, the depthwise
                     convolutions and the squeeze-excitation layers stay FP32:
                     quantizing them changed the top class on 1 clip in 8 and
                     was slower in WebAssembly. Calibrated on ESC-50 folds 1-2
                     (two clips per class), compared with FP32 on fold 5 (two
                     clips per class, 100 clips).

  pip install onnx onnxruntime numpy pillow scipy
  python3 -I scripts/quantize_models.py --coco DIR --esc50 DIR --esc50-calib LIST --esc50-eval LIST

LIST files hold ESC-50 file names, one per line. The lists used for the
published models are in scripts/esc50-calib.txt and scripts/esc50-eval.txt.

Writes models/yolo26n-int8.onnx, models/efficientat-mn04-int8.onnx and
models/variants.json. The datasets are only read here, never shipped.
"""
import argparse
import gzip
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


# ---------------------------------------------------------------- helpers
def wire_size(path):
    return len(gzip.compress(Path(path).read_bytes(), compresslevel=6))


def session(path, threads=4):
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def prepare(src, dst):
    """ONNX Runtime's recommended pre-pass; falls back to the plain model."""
    try:
        quant_pre_process(str(src), str(dst), skip_symbolic_shape=True)
        return dst
    except Exception as e:  # dynamic shapes can defeat the pre-pass: quantize as is
        print("  pre-process skipped:", str(e)[:120])
        return src


class ListReader(CalibrationDataReader):
    def __init__(self, feeds):
        self.feeds = iter(feeds)

    def get_next(self):
        return next(self.feeds, None)


# ---------------------------------------------------------------- YOLO26n
def letterbox(img, s):
    iw, ih = img.size
    r = min(s / iw, s / ih)
    nw, nh = round(iw * r), round(ih * r)
    dx, dy = (s - nw) // 2, (s - nh) // 2
    canvas = Image.new("RGB", (s, s), (114, 114, 114))
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (dx, dy))
    x = np.asarray(canvas, np.float32).transpose(2, 0, 1)[None] / 255.0
    return x, r, dx, dy


def box_iou(a, b):
    # a: (m, 4), b: (n, 4), xyxy
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def decode(out, r, dx, dy, iw, ih, conf, iou_thr, max_det=300):
    p = out[0]  # (84, N)
    scores = p[4:]
    cls = scores.argmax(0)
    sc = scores.max(0)
    k = sc > conf
    if not k.any():
        return np.zeros((0, 6), np.float32)
    cx, cy, w, h = p[0, k], p[1, k], p[2, k], p[3, k]
    boxes = np.stack([(cx - w / 2 - dx) / r, (cy - h / 2 - dy) / r, (cx + w / 2 - dx) / r, (cy + h / 2 - dy) / r], 1)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, iw)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, ih)
    det = np.concatenate([boxes, sc[k, None], cls[k, None].astype(np.float32)], 1)
    det = det[det[:, 4].argsort()[::-1]]
    keep = []
    for c in np.unique(det[:, 5]):  # per-class NMS
        d = det[det[:, 5] == c]
        alive = np.ones(len(d), bool)
        for i in range(len(d)):
            if not alive[i]:
                continue
            keep.append(d[i])
            if i + 1 < len(d):
                alive[i + 1:] &= box_iou(d[i:i + 1, :4], d[i + 1:, :4])[0] <= iou_thr
    if not keep:
        return np.zeros((0, 6), np.float32)
    keep = np.array(keep)
    return keep[keep[:, 4].argsort()[::-1]][:max_det]


def compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return np.trapezoid(np.interp(x, mrec, mpre), x)


def mean_ap(preds, gts):
    """COCO-style mAP50 and mAP50-95 (101-point), classes present in the labels."""
    thr = np.linspace(0.5, 0.95, 10)
    tps, confs, pcls, tcls = [], [], [], []
    for p, g in zip(preds, gts):
        tp = np.zeros((len(p), 10), bool)
        if len(p) and len(g):
            ious = box_iou(g[:, 1:], p[:, :4])
            same = g[:, 0:1] == p[None, :, 5][0]
            for j, t in enumerate(thr):
                gi, di = np.where((ious >= t) & same)
                if len(gi):
                    m = np.stack([gi, di, ious[gi, di]], 1)
                    m = m[m[:, 2].argsort()[::-1]]
                    m = m[np.unique(m[:, 1], return_index=True)[1]]
                    m = m[np.unique(m[:, 0], return_index=True)[1]]
                    tp[m[:, 1].astype(int), j] = True
        tps.append(tp)
        confs.append(p[:, 4])
        pcls.append(p[:, 5])
        tcls.append(g[:, 0] if len(g) else np.zeros(0))
    tp, conf, pc, tc = np.concatenate(tps), np.concatenate(confs), np.concatenate(pcls), np.concatenate(tcls)
    order = np.argsort(-conf)
    tp, pc = tp[order], pc[order]
    aps = []
    for c in np.unique(tc):
        k = pc == c
        n_l = (tc == c).sum()
        if not k.any():
            aps.append(np.zeros(10))
            continue
        tpc = tp[k].cumsum(0)
        fpc = (~tp[k]).cumsum(0)
        recall = tpc / n_l
        precision = tpc / (tpc + fpc)
        aps.append([compute_ap(recall[:, j], precision[:, j]) for j in range(10)])
    aps = np.array(aps)
    return float(aps[:, 0].mean()), float(aps.mean())


def agreement(ref, var, iou_thr=0.5):
    """F1 of the variant's detections against the FP32 ones (same class, IoU >= 0.5)."""
    if not len(ref) and not len(var):
        return 1.0
    if not len(ref) or not len(var):
        return 0.0
    ious = box_iou(ref[:, :4], var[:, :4]) * (ref[:, 5:6] == var[None, :, 5][0])
    matched, used = 0, set()
    for i in np.argsort(-ref[:, 4]):
        j = int(np.argmax(np.where([jj not in used for jj in range(len(var))], ious[i], -1)))
        if ious[i, j] >= iou_thr and j not in used:
            used.add(j)
            matched += 1
    p, r = matched / len(var), matched / len(ref)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def yolo(coco_dir):
    src = MODELS / "yolo26n.onnx"
    dst = MODELS / "yolo26n-int8.onnx"
    imgs = sorted((Path(coco_dir) / "images" / "train2017").glob("*.jpg"))
    calib, evals = imgs[:64], imgs[64:]
    print(f"YOLO26n: calibrate on {len(calib)} images, evaluate on {len(evals)}")
    model = onnx.load(str(src))
    keep = [n.name for n in model.graph.node if n.name.startswith(("/model.23/", "/model.0/"))]
    with tempfile.TemporaryDirectory() as tmp:
        pre = prepare(src, Path(tmp) / "pre.onnx")
        feeds = [{"images": letterbox(Image.open(f).convert("RGB"), 320)[0]} for f in calib]
        quantize_static(
            str(pre), str(dst), ListReader(feeds),
            quant_format=QuantFormat.QDQ, per_channel=True,
            weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
            op_types_to_quantize=["Conv", "MatMul"], nodes_to_exclude=keep,
            calibrate_method=CalibrationMethod.Percentile,
        )
    out = {"bytes": dst.stat().st_size, "wire": wire_size(dst)}
    s_ref, s_var = session(src), session(dst)
    for size in (640, 320):
        preds_ref, preds_var, gts, agree = [], [], [], []
        for f in evals:
            img = Image.open(f).convert("RGB")
            iw, ih = img.size
            x, r, dx, dy = letterbox(img, size)
            o_ref = s_ref.run(None, {"images": x})[0]
            o_var = s_var.run(None, {"images": x})[0]
            preds_ref.append(decode(o_ref, r, dx, dy, iw, ih, 0.001, 0.7))
            preds_var.append(decode(o_var, r, dx, dy, iw, ih, 0.001, 0.7))
            agree.append(agreement(decode(o_ref, r, dx, dy, iw, ih, 0.25, 0.45), decode(o_var, r, dx, dy, iw, ih, 0.25, 0.45)))
            lab = Path(coco_dir) / "labels" / "train2017" / (f.stem + ".txt")
            g = np.loadtxt(lab, ndmin=2) if lab.exists() and lab.stat().st_size else np.zeros((0, 5))
            if len(g):
                cx, cy, w, h = g[:, 1] * iw, g[:, 2] * ih, g[:, 3] * iw, g[:, 4] * ih
                g = np.stack([g[:, 0], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
            gts.append(g)
        m50_ref, m_ref = mean_ap(preds_ref, gts)
        m50_var, m_var = mean_ap(preds_var, gts)
        out[str(size)] = {
            "map50": {"base": round(m50_ref, 4), "variant": round(m50_var, 4)},
            "map50_95": {"base": round(m_ref, 4), "variant": round(m_var, 4)},
            "agreement_f1": round(float(np.mean(agree)), 4),
        }
        print(f"  {size} px: mAP50 {m50_ref:.3f} -> {m50_var:.3f}, mAP50-95 {m_ref:.3f} -> {m_var:.3f}, agreement F1 {np.mean(agree):.3f}")
    return out


# ---------------------------------------------------------------- EfficientAT mn04
def load_wav(path, sr=32000):
    rate, x = wavfile.read(path)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    x /= 32768.0
    if rate != sr:
        g = np.gcd(rate, sr)
        x = resample_poly(x, sr // g, rate // g).astype(np.float32)
    return x[None, :]


def audio(esc_dir, calib_list, eval_list):
    src = MODELS / "efficientat-mn04.onnx"
    dst = MODELS / "efficientat-mn04-int8.onnx"
    calib = [Path(esc_dir) / n for n in Path(calib_list).read_text().split()]
    evals = [Path(esc_dir) / n for n in Path(eval_list).read_text().split()]
    print(f"EfficientAT mn04: calibrate on {len(calib)} clips, compare on {len(evals)}")
    model = onnx.load(str(src))

    def pointwise(n):
        a = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
        return a.get("group", 1) == 1 and tuple(a.get("kernel_shape", ())) == (1, 1)

    quantize = [n.name for n in model.graph.node if n.name.startswith("/net/") and (
        (n.op_type == "Conv" and pointwise(n)) or (n.op_type == "Gemm" and n.name.startswith("/net/classifier/")))]
    with tempfile.TemporaryDirectory() as tmp:
        pre = prepare(src, Path(tmp) / "pre.onnx")
        feeds = [{"waveform": load_wav(f)} for f in calib]
        quantize_static(
            str(pre), str(dst), ListReader(feeds),
            quant_format=QuantFormat.QDQ, per_channel=True,
            weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
            op_types_to_quantize=["Conv", "Gemm"], nodes_to_quantize=quantize,
            calibrate_method=CalibrationMethod.Percentile,
        )
    s_ref, s_var = session(src), session(dst)
    top1, top5, mad = [], [], []
    for f in evals:
        x = load_wav(f)
        p_ref = s_ref.run(None, {"waveform": x})[0].reshape(-1)
        p_var = s_var.run(None, {"waveform": x})[0].reshape(-1)
        a, b = np.argsort(-p_ref)[:5], np.argsort(-p_var)[:5]
        top1.append(a[0] == b[0])
        top5.append(len(set(a) & set(b)) / 5)
        mad.append(float(np.abs(p_ref - p_var).mean()))
    out = {
        "bytes": dst.stat().st_size, "wire": wire_size(dst),
        "top1_agree": round(float(np.mean(top1)), 4), "top5_overlap": round(float(np.mean(top5)), 4),
        "mean_abs_diff": round(float(np.mean(mad)), 5),
    }
    print(f"  top-1 agreement {out['top1_agree']:.2f}, top-5 overlap {out['top5_overlap']:.2f}, mean |diff| {out['mean_abs_diff']:.4f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True, help="coco128 folder (images/train2017, labels/train2017)")
    ap.add_argument("--esc50", required=True, help="folder with the ESC-50 wav files")
    ap.add_argument("--esc50-calib", required=True, help="text file: clip names for calibration")
    ap.add_argument("--esc50-eval", required=True, help="text file: clip names for the comparison")
    a = ap.parse_args()
    y = yolo(a.coco)
    s = audio(a.esc50, a.esc50_calib, a.esc50_eval)
    info = {
        "schema": "permacomptest-variants/1",
        "tool": f"onnxruntime {ort.__version__} quantize_static, QDQ, per-channel int8 weights, uint8 activations, percentile calibration (99.999)",
        "variants": {
            "yolo26n-int8": {
                "base": "yolo26n", "precision": "int8", "bytes": y["bytes"], "wire": y["wire"],
                "quantized": "Conv and MatMul layers; the first convolution and the detection head stay FP32",
                "calibration": "coco128 images 1-64 at 320 px",
                "eval": {"dataset": "coco128 images 65-128 with their labels", "640": y["640"], "320": y["320"]},
            },
            "efficientat-mn04-int8": {
                "base": "efficientat-mn04", "precision": "int8", "bytes": s["bytes"], "wire": s["wire"],
                "quantized": "pointwise (1x1) convolutions and the classifier; the log-mel front-end, first, depthwise and squeeze-excitation layers stay FP32",
                "calibration": "ESC-50 folds 1-2, two clips per class (100 clips)",
                "eval": {"dataset": "ESC-50 fold 5, two clips per class (100 clips), compared with FP32",
                         "top1_agree": s["top1_agree"], "top5_overlap": s["top5_overlap"], "mean_abs_diff": s["mean_abs_diff"]},
            },
        },
    }
    (MODELS / "variants.json").write_text(json.dumps(info, indent=2) + "\n")
    print("wrote models/variants.json")


if __name__ == "__main__":
    main()
