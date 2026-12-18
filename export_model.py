"""Offline only. Pass the notebook's tuned state_dict. Requires PyTorch."""
import sys
from pathlib import Path
import torch

state = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
parts = []
channels = 3
for layer, outputs in zip([0, 3, 7, 10, 14, 17], [32, 32, 64, 64, 128, 128]):
    conv = f"features.{layer}."
    norm = f"features.{layer+1}."
    weight = state[conv+"weight"]
    assert tuple(weight.shape) == (outputs, channels, 3, 3)
    scale = state[norm+"weight"] / (state[norm+"running_var"] + 1e-5).sqrt()
    bias = (state[conv+"bias"] - state[norm+"running_mean"]) * scale + state[norm+"bias"]
    parts.extend([weight * scale[:, None, None, None], bias])
    channels = outputs
for layer, size in [(2, (256, 8192)), (5, (10, 256))]:
    weight = state[f"classifier.{layer}.weight"]
    assert tuple(weight.shape) == size
    parts.extend([weight, state[f"classifier.{layer}.bias"]])
flat = torch.cat([v.flatten() for v in parts])
assert torch.isfinite(flat).all()
Path("static/tuned.bin").write_bytes(flat.numpy().astype("<f4").tobytes())
