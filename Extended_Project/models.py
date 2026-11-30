"""CPU/CUDA inference adapters for the weight layouts used in the report.

The GNN math follows the archived Metal implementations in source/. These
adapters deliberately accept encoded tensors, so graph construction does not
silently change when moving a checkpoint between execution backends.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from source.cnn_model import PeriodicCNN


class EventGNN(nn.Module):
    def __init__(self, width, depth, descriptors, bound_operations):
        super().__init__()
        self.encoder = nn.Linear(12, width)
        self.passes = nn.ModuleList(nn.Linear(3 * width, width) for _ in range(depth))
        self.ctx = nn.Linear(12, 32)
        self.bound_operations = bound_operations
        if bound_operations:
            self.participant = nn.Linear(width, 16)
            self.operation = nn.Sequential(nn.Linear(41, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        joint_features = 4 * width + 32 + descriptors + (32 if bound_operations else 0)
        self.joint = nn.Sequential(nn.Linear(joint_features, 128), nn.ReLU(),
                                   nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 4))

    def forward(self, node, edge, mask, ctx, member, dp, desc, ids=None, roles=None):
        mask_columns = mask.unsqueeze(-1)
        h = F.relu(self.encoder(node)) * mask_columns
        for layer in self.passes:
            neighborhoods = torch.cat((h, edge[:, 0] @ h, edge[:, 1] @ h), dim=-1)
            h = (h + F.relu(layer(neighborhoods))) * mask_columns
        whole = h.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        glob = torch.cat((whole, F.relu(self.ctx(ctx))), dim=-1)
        glob = glob.unsqueeze(1).expand(-1, member.shape[1], -1)
        counts = member.sum(-1, keepdim=True).clamp_min(1)
        mean = (member @ h) / counts
        spread = ((member @ (h * h)) / counts - mean * mean).clamp_min(0).add(1e-5).sqrt()
        features = [glob, mean, spread, dp @ h, desc]
        if self.bound_operations:
            if ids is None or roles is None:
                raise ValueError("M4 requires participant IDs and operation descriptors.")
            parts = self.participant(h)
            batch = torch.arange(h.shape[0], device=h.device)[:, None, None]
            first = parts[batch, ids[..., 0].clamp_min(0)]
            second = parts[batch, ids[..., 1].clamp_min(0)] * (ids[..., 1:] >= 0)
            tokens = self.operation(torch.cat((first + second, (first - second).abs(), roles), -1))
            features.append((tokens * (ids[..., :1] >= 0)).sum(2))
        return self.joint(torch.cat(features, dim=-1))


def read_weights(path):
    if path.suffix == ".pt":
        state = torch.load(path, map_location="cpu", weights_only=True)
        return state.get("model", state)
    from safetensors.torch import load_file
    state = load_file(str(path), device="cpu")
    return {name.replace(".layers.", "."): tensor for name, tensor in state.items()}


def load_model(entry, package_root, device="cpu"):
    state = read_weights(package_root / entry["file"])
    if entry["architecture"] == "periodic_cnn":
        model = PeriodicCNN(width=state["core.weight"].shape[0])
    else:
        width = state["encoder.weight"].shape[0]
        depth = sum(name.startswith("passes.") and name.endswith(".weight") for name in state)
        bound = "participant.weight" in state
        desc = state["joint.0.weight"].shape[1] - 4 * width - 32 - (32 if bound else 0)
        model = EventGNN(width, depth, desc, bound)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def verify_models(package_root, inputs_root=None, *, device="cpu"):
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. In Colab, select Runtime → Change runtime type → GPU.")
    root = Path(package_root)
    rows = json.loads((root / "weights/manifest.json").read_text())
    failures = [entry["id"] for entry in rows if not entry.get("file")]
    if failures:
        raise FileNotFoundError("Missing report checkpoints: " + ", ".join(failures))
    results = []
    for entry in rows:
        model = load_model(entry, root, device)
        params = sum(p.numel() for p in model.parameters())
        if entry.get("parameters"):
            assert params == entry["parameters"], (entry["id"], params, entry["parameters"])
        row = dict(model=entry["id"], parameters=params, loaded=True,
                   device=str(next(model.parameters()).device))
        fixture = Path(inputs_root) / "model_inputs" / (entry["architecture"] + ".npz") if inputs_root else None
        if fixture is not None:
            if not fixture.is_file():
                raise FileNotFoundError(f"Missing encoded inference input: {fixture}")
            keys = {
                "legacy_gnn": ("node", "edge", "mask", "ctx", "member", "dp", "desc"),
                "m4_gnn": ("node", "edge", "mask", "ctx", "member", "dp", "desc", "ids", "roles"),
                "periodic_cnn": ("image", "phase", "node", "mask", "ctx", "member", "dp", "desc", "ids", "roles"),
            }[entry["architecture"]]
            with np.load(fixture, allow_pickle=False) as batch, torch.inference_mode():
                scores = model(*(torch.from_numpy(batch[k]).to(device) for k in keys))
            if scores.device.type != device.type:
                raise RuntimeError(f"{entry['id']} produced scores on {scores.device}; requested {device}")
            assert scores.ndim == 3 and scores.shape[-1] == 4 and torch.isfinite(scores).all()
            row["candidates_in_frozen_menu"] = scores.shape[1]
            row["selected_candidate"] = int(scores[0, :, 0].argmax())
        results.append(row)
    return results
