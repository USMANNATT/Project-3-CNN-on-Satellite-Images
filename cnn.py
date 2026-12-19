"""EuroSATCNN inference with the existing batch-normalization-folded weights."""
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def load_weights():
    raw = (Path(__file__).parent / "model/tuned.bin").read_bytes()
    if hashlib.sha256(raw).hexdigest() != json.loads((Path(__file__).parent / "results.json").read_text())["weights_sha256"]:
        raise ValueError("Unexpected checkpoint")
    data = np.frombuffer(raw, dtype="<f4")
    offset = 0

    def take(n):
        nonlocal offset
        offset += n
        return data[offset-n:offset]

    layers = []
    channels = 3
    for width in (32, 32, 64, 64, 128, 128):
        layers.append((take(width * channels * 9).reshape(width, -1), take(width)))
        channels = width
    for inputs, outputs in ((8192, 256), (256, 10)):
        layers.append((take(inputs * outputs).reshape(outputs, inputs), take(outputs)))
    if offset != data.size:
        raise ValueError("Invalid layer sizes")
    return tuple(layers)


def predict(encoded, layers):
    if not isinstance(encoded, str) or len(encoded) != 16384:
        raise ValueError("Expected a 64 by 64 RGB image")
    rgb = np.frombuffer(base64.b64decode(encoded, validate=True), dtype=np.uint8).reshape(64, 64, 3)
    x = ((rgb / 255 - [.3439, .3800, .4076]) / [.2024, .1367, .1154]).astype(np.float32)
    x = x.transpose(2, 0, 1)
    for i, (weight, bias) in enumerate(layers[:6]):
        side = x.shape[-1]
        padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        windows = sliding_window_view(padded, (3, 3), axis=(1, 2))
        patches = windows.transpose(0, 3, 4, 1, 2).reshape(-1, side * side)
        x = np.maximum(weight @ patches + bias[:, None], 0).reshape(-1, side, side)
        if i % 2:
            x = x.reshape(-1, side//2, 2, side//2, 2).max(axis=(2, 4))
    x = x.ravel()
    for weight, bias in layers[6:]:
        x = weight @ x + bias
        if len(x) == 256:
            x = np.maximum(x, 0)
    exp = np.exp(x - x.max())
    return (exp / exp.sum()).tolist()
