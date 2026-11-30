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


def draw():
    values, selected = load_panel()
    style(True)
    fig = plt.figure(figsize=(6.95, 2.76), layout="constrained")
    layout = fig.add_gridspec(1, 2, width_ratios=[1.15, 1])
    ax = fig.add_subplot(layout[0], projection="3d", proj_type="ortho")
    plane = fig.add_subplot(layout[1])
    ax.view_init(elev=24, azim=-58)
    base = dict(s=8, color="#7e8892", alpha=.45, linewidths=0)
    feature = dict(s=23, marker="o", color="#b71c1c", edgecolors="white", linewidths=.5)
    for target, coords in ((ax, (0, 1, 2)), (plane, (0, 1))):
        target.scatter(*[values[:, k] for k in coords], **base)
        target.scatter(*[values[selected, k] for k in coords], **feature)
        target.set_xlabel(r"$E_x/E_s$", labelpad=1)
        target.set_ylabel(r"$E_y/E_s$", labelpad=1)
        target.set_xticks([0, .5, 1])
        target.set_yticks([0, .5, 1])
        target.set_xlim(0, 1)
        target.set_ylim(0, 1)
    ax.set_zlabel(r"$G_{xy}/E_s$", labelpad=0)
    ax.set_zticks([0, .15, .30])
    ax.tick_params(pad=0)
    ax.set_box_aspect((1, 1, .77), zoom=.88)
    ax.grid(False)
    plane.set_aspect("equal")
    plane.spines[["top", "right"]].set_visible(False)
    ax.set_title("三项归一化模量", pad=0)
    plane.set_title("沿剪切模量轴投影", pad=4)
    plane.legend(handles=[Line2D([], [], ls="", marker="o", color="#7e8892", ms=4, label="全部 245 种单胞"),
                          Line2D([], [], ls="", marker="o", color="#b71c1c", ms=5, label="24 项设计需求")],
                 loc="lower right", fontsize=8)
    fig.savefig(ROOT / "figures/metaset_stiffness_panel_zh.pdf", bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


if __name__ == "__main__":
    draw()
