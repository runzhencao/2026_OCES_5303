"""Run the reported SIMP stopping rule on a fresh sequence of binary designs."""
import numpy as np

from . import select_device
from .topology import _components


def rank(row):
    if row["feasible"]:
        return (3, -row["rho"])
    if row["connected"]:
        return (2, -row["deficit"])
    return (1, row["winding"], -row["components"], -row["deficit"])


def run(initial, limits, max_steps=96, *, device=None):
    from .binary_q4 import solve
    from .density import designs

    device = select_device(device)

    def evaluate(step, mask):
        mechanics = solve(mask, device=device)
        components = _components(mask, periodic=True)
        connected = len(components) == 1 and components[0]["spans_periodic_plane"]
        moduli = np.asarray(mechanics["moduli"], dtype=np.float32)
        deficit = float(np.maximum(0, 1 - moduli / limits).sum(dtype=np.float32))
        return dict(
            step=step,
            rho=float(mask.mean(dtype=np.float32)),
            connected=connected,
            components=len(components),
            winding=max((c["winding_rank"] for c in components), default=0),
            deficit=deficit,
            feasible=connected and deficit == 0,
            Ex=float(moduli[0]),
            Ey=float(moduli[1]),
            Gxy=float(moduli[2]),
            residual=mechanics["residual"],
        )

    limits = np.asarray(limits, dtype=np.float32)
    current = initial >= 0.5
    rows = [evaluate(0, current)]
    masks = [current]
    best, stale = rank(rows[0]), 0
    for step, mask, _ in designs(initial, limits, steps=max_steps, device=device):
        row = evaluate(step, mask)
        rows.append(row)
        masks.append(mask)
        score = rank(row)
        stale = 0 if score > best else stale + 1
        best = max(best, score)
        if stale >= 12:
            return rows, np.stack(masks), "patience"
    return rows, np.stack(masks), "max_rounds"
