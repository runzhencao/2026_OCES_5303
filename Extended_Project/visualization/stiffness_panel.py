"""Plot the frozen METASET modulus measurements and the 24 benchmark requirements."""
import csv
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from m4_figures.draw import plt, style

ROOT = Path(__file__).resolve().parent


def load_panel():
    with (ROOT / "data/metaset_stiffness_panel.csv").open() as stream:
        records = list(csv.DictReader(stream))
    values = np.array([[float(r[k]) for k in ("Ex", "Ey", "Gxy")] for r in records])
    selected = np.array([i for i, r in enumerate(records) if r["task"]])
    with (ROOT / "data/benchmark_requirements.csv").open() as stream:
        demands = {r["task"]: [float(r[k]) for k in ("Ex_min", "Ey_min", "Gxy_min")]
                   for r in csv.DictReader(stream)}
    if (len(records), len(selected), len(demands)) != (245, 24, 24):
        raise ValueError("Unexpected number of reference cells or demands")
    for i in selected:
        np.testing.assert_allclose(values[i], demands[records[i]["task"]], rtol=0, atol=1.e-14)
    normalized = (values - values.min(axis=0)) / np.ptp(values, axis=0)
    distances = np.linalg.norm(normalized[:, None] - normalized[selected], axis=2)
    groups = np.argmin(distances, axis=1)
    for group, i in enumerate(selected):
        members = np.flatnonzero(groups == group)
        if len(members) != int(records[i]["represented"]):
            raise ValueError(f"Membership count disagrees for {records[i]['task']}")
        within = normalized[members]
        medoid = members[np.linalg.norm(within[:, None] - within, axis=2).sum(axis=1).argmin()]
        if medoid != i:
            raise ValueError(f"Representative differs from the observed medoid in group {group}")
    return values, selected


def draw(zh=True):
    values, selected = load_panel()
    style(zh)
    fig = plt.figure(figsize=(8.2, 2.12))
    layout = fig.add_gridspec(1, 4, width_ratios=[1.3, 1, 1, 1], left=.02, right=.99,
                              bottom=.22, top=.93, wspace=.48)
    axes = [fig.add_subplot(layout[0], projection="3d", proj_type="ortho")]
    axes.extend(fig.add_subplot(layout[i]) for i in range(1, 4))
    names = [r"$E_x/E_s$", r"$E_y/E_s$", r"$G_{xy}/E_s$"]
    for ax, coords in zip(axes, ((0, 1, 2), (0, 1), (0, 2), (1, 2)), strict=True):
        ax.scatter(*[values[:, k] for k in coords], s=7, color="#788999", alpha=.5, linewidths=0)
        ax.scatter(*[values[selected, k] for k in coords], s=14, color="#ba3429", edgecolors="white", linewidths=.35)
        ax.set_xlabel(names[coords[0]], labelpad=1)
        ax.set_ylabel(names[coords[1]], labelpad=0)
        ax.tick_params(labelsize=7, pad=1)
        if len(coords) == 3:
            ax.set_zlabel(names[2], labelpad=-2, fontsize=8)
            ax.view_init(24, -58)
            ax.set_box_aspect((1, 1, .77), zoom=.76)
        else:
            ax.set_box_aspect(1)
            ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / f"figures/metaset_stiffness_panel_{'zh' if zh else 'en'}.pdf", bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


if __name__ == "__main__":
    draw()
    draw(False)
