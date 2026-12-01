#!/usr/bin/env python3
"""Export an EfficientAT MobileNetV3 AudioSet tagger to ONNX, mel front-end included.

The ONNX graph takes raw mono audio at 32 kHz, shape [1, samples], and returns
527 AudioSet class probabilities (sigmoid), shape [1, 527]. The log-mel
front-end (pre-emphasis, STFT, Kaldi mel banks, log, normalisation) is part of
the graph, so the browser only has to resample audio to 32 kHz.

Weights: https://github.com/fschmid56/EfficientAT/releases (MIT licence).
The network definition below is a trimmed copy of EfficientAT's
models/mn/*.py (MIT, Copyright (c) 2022 Florian Schmid), kept to what the
"mlp" head with channel squeeze-excitation needs.

    pip install torch torchvision onnx onnxruntime
    python3 -I scripts/export_audio_model.py --name mn04_as \\
        --weights mn04_as_mAP_432.pt --labels class_labels_indices.csv \\
        --out models/efficientat-mn04.onnx
"""
import argparse
import csv
import json
import math
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops.misc import ConvNormActivation

WIDTH = {"mn01": 0.1, "mn02": 0.2, "mn04": 0.4, "mn05": 0.5, "mn10": 1.0, "mn20": 2.0, "mn30": 3.0, "mn40": 4.0}


# ---------------------------------------------------------------- network (from EfficientAT, MIT)
def make_divisible(v, divisor, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def cnn_out_size(in_size, padding, dilation, kernel, stride):
    return math.floor((in_size + 2 * padding - dilation * (kernel - 1) - 1) / stride + 1)


class SqueezeExcitation(nn.Module):
    def __init__(self, input_dim, squeeze_dim, se_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, squeeze_dim)
        self.fc2 = nn.Linear(squeeze_dim, input_dim)
        self.se_dim = [d for d in (1, 2, 3) if d != se_dim]
        self.activation = nn.ReLU()
        self.scale_activation = nn.Sigmoid()

    def forward(self, x):
        scale = torch.mean(x, self.se_dim, keepdim=True)
        shape = scale.size()
        scale = self.fc2(self.activation(self.fc1(scale.squeeze(2).squeeze(2))))
        return self.scale_activation(scale).view(shape) * x


class ConcurrentSEBlock(nn.Module):
    """Channel-only SE with 'max' aggregation (EfficientAT defaults)."""

    def __init__(self, c_dim, se_r=4):
        super().__init__()
        self.conc_se_layers = nn.ModuleList([SqueezeExcitation(c_dim, make_divisible(c_dim // se_r, 8), 1)])

    def forward(self, x):
        return torch.max(torch.stack([layer(x) for layer in self.conc_se_layers], dim=0), dim=0)[0]


class InvertedResidualConfig:
    def __init__(self, input_channels, kernel, expanded_channels, out_channels, use_se, activation, stride, dilation, width_mult):
        adj = lambda c: make_divisible(c * width_mult, 8)
        self.input_channels = adj(input_channels)
        self.kernel = kernel
        self.expanded_channels = adj(expanded_channels)
        self.out_channels = adj(out_channels)
        self.use_se = use_se
        self.use_hs = activation == "HS"
        self.stride = stride
        self.dilation = dilation


class InvertedResidual(nn.Module):
    def __init__(self, cnf, norm_layer):
        super().__init__()
        self.use_res_connect = cnf.stride == 1 and cnf.input_channels == cnf.out_channels
        act = nn.Hardswish if cnf.use_hs else nn.ReLU
        layers = []
        if cnf.expanded_channels != cnf.input_channels:
            layers.append(ConvNormActivation(cnf.input_channels, cnf.expanded_channels, kernel_size=1,
                                             norm_layer=norm_layer, activation_layer=act))
        stride = 1 if cnf.dilation > 1 else cnf.stride
        layers.append(ConvNormActivation(cnf.expanded_channels, cnf.expanded_channels, kernel_size=cnf.kernel,
                                         stride=stride, dilation=cnf.dilation, groups=cnf.expanded_channels,
                                         norm_layer=norm_layer, activation_layer=act))
        if cnf.use_se:
            layers.append(ConcurrentSEBlock(cnf.expanded_channels))
        layers.append(ConvNormActivation(cnf.expanded_channels, cnf.out_channels, kernel_size=1,
                                         norm_layer=norm_layer, activation_layer=None))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        y = self.block(x)
        return y + x if self.use_res_connect else y


class MN(nn.Module):
    def __init__(self, width_mult, num_classes=527):
        super().__init__()
        c = partial(InvertedResidualConfig, width_mult=width_mult)
        setting = [
            c(16, 3, 16, 16, False, "RE", 1, 1), c(16, 3, 64, 24, False, "RE", 2, 1), c(24, 3, 72, 24, False, "RE", 1, 1),
            c(24, 5, 72, 40, True, "RE", 2, 1), c(40, 5, 120, 40, True, "RE", 1, 1), c(40, 5, 120, 40, True, "RE", 1, 1),
            c(40, 3, 240, 80, False, "HS", 2, 1), c(80, 3, 200, 80, False, "HS", 1, 1), c(80, 3, 184, 80, False, "HS", 1, 1),
            c(80, 3, 184, 80, False, "HS", 1, 1), c(80, 3, 480, 112, True, "HS", 1, 1), c(112, 3, 672, 112, True, "HS", 1, 1),
            c(112, 5, 672, 160, True, "HS", 2, 1), c(160, 5, 960, 160, True, "HS", 1, 1), c(160, 5, 960, 160, True, "HS", 1, 1),
        ]
        last_channel = make_divisible(1280 * width_mult, 8)
        norm = partial(nn.BatchNorm2d, eps=0.001, momentum=0.01)
        layers = [ConvNormActivation(1, setting[0].input_channels, kernel_size=3, stride=2, norm_layer=norm,
                                     activation_layer=nn.Hardswish)]
        layers += [InvertedResidual(s, norm) for s in setting]
        last_in = setting[-1].out_channels
        layers.append(ConvNormActivation(last_in, 6 * last_in, kernel_size=1, norm_layer=norm, activation_layer=nn.Hardswish))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(start_dim=1), nn.Linear(6 * last_in, last_channel),
            nn.Hardswish(), nn.Dropout(p=0.2), nn.Linear(last_channel, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------- front-end (AugmentMelSTFT, eval mode)
def kaldi_mel_banks(num_bins=128, n_fft=1024, sr=32000, low=0.0, high=15000.0):
    """torchaudio.compliance.kaldi.get_mel_banks without VTLN warping, padded to n_fft/2+1 bins."""
    mel = lambda f: 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)
    ml, mh = mel(low), mel(high)
    delta = (mh - ml) / (num_bins + 1)
    b = np.arange(num_bins, dtype=np.float64)[:, None]
    left, center, right = ml + b * delta, ml + (b + 1) * delta, ml + (b + 2) * delta
    m = mel((sr / n_fft) * np.arange(n_fft // 2, dtype=np.float64))[None, :]
    banks = np.maximum(0.0, np.minimum((m - left) / (center - left), (right - m) / (right - center)))
    return np.pad(banks, ((0, 0), (0, 1))).astype(np.float32)


class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mel", torch.from_numpy(kaldi_mel_banks()))
        self.register_buffer("window", torch.hann_window(800, periodic=False))
        self.register_buffer("pre", torch.tensor([[[-0.97, 1.0]]]))

    def forward(self, wav):
        x = F.conv1d(wav.unsqueeze(1), self.pre).squeeze(1)
        spec = torch.stft(x, 1024, hop_length=320, win_length=800, window=self.window, center=True,
                          normalized=False, onesided=True, return_complex=False)
        power = (spec ** 2).sum(dim=-1)
        return (torch.log(torch.matmul(self.mel, power) + 1e-5) + 4.5) / 5.0


class Tagger(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.fe = Frontend()
        self.net = net

    def forward(self, wav):
        return torch.sigmoid(self.net(self.fe(wav).unsqueeze(1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="e.g. mn04_as or mn10_as")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--labels", required=True, help="class_labels_indices.csv from EfficientAT/AudioSet")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    net = MN(WIDTH[a.name[:4]])
    state = torch.load(a.weights, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    model = Tagger(net).eval()

    with open(a.labels, newline="") as f:
        labels = [row["display_name"] for row in csv.DictReader(f)]
    assert len(labels) == 527, len(labels)

    wav = torch.randn(1, 32000 * 3) * 0.1
    with torch.no_grad():
        ref = model(wav)
    torch.onnx.export(model, (wav,), a.out, input_names=["waveform"], output_names=["probs"],
                      dynamic_axes={"waveform": {1: "samples"}}, opset_version=18, dynamo=False)
    with open(a.out.replace(".onnx", ".labels.json"), "w") as f:
        json.dump(labels, f)
    params = sum(p.numel() for p in net.parameters())
    print(f"[ok] {a.out}: {params} params, torch max prob {float(ref.max()):.4f}")


if __name__ == "__main__":
    main()
