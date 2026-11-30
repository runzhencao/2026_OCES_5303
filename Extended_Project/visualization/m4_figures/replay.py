"""Render the recorded N100 design steps from both OCES cases as H.264 movies."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from draw import chart, load_data, mask, style


TRACKS = {
    "M1": dict(color=".40", ls=(0, (2, 1)), marker="v"),
    "M2": dict(color=".49", ls=(0, (6, 2, 1, 2)), marker="s"),
    "M3": dict(color=".20", ls=":", marker="^"),
    "M4-2": dict(color=".27", ls="--", marker="D"),
    "M4-3": dict(color=".03", ls="-", marker="o"),
    "SIMP": dict(color=".45", ls="-.", marker="x"),
}
NAMES = {"M4-2": "M4, 2 layers", "M4-3": "M4, 3 layers"}
MONO = ListedColormap(["white", "black"])


def ratio_label(value):
    return "<0.01×" if 0 < value < .005 else f"{value:.2f}×"


def move_label(row):
    action = row["action"]
    if action is None:
        return "Shared starting geometry"
    op = action["op"]
    if op == "pressure":
        count = len(action["cores"])
        return f"Pressure update on {count} " + ("core" if count == 1 else "cores")
    kind = action.get("kind", "")
    if op == "fusion":
        return f"Fusion of {kind} cores"
    if op == "split":
        return f"Split of a {kind} core"
    return op.replace("_", " ").capitalize()


def render(task, case, outdir, fps):
    style(False)
    fig = plt.figure(figsize=(13.0, 6.25), dpi=120, facecolor="white")
    # Fixed axes ensure the geometry and both metric scales stay constant during playback.
    top = fig.add_gridspec(1, 7, left=.035, right=.986, bottom=.536, top=.84, wspace=.20)
    curves = fig.add_gridspec(1, 2, left=.072, right=.985, bottom=.14, top=.407, wspace=.18)
    note = fig.text(.04, .90, "", fontsize=11)
    title = fig.text(.04, .954, "", fontsize=17, va="center")
    fig.text(.982, .95, "Black = solid material", ha="right", fontsize=11)
    limits = np.asarray(case["limits"])
    methods = list(TRACKS)
    records = [case["arms"][key]["frames"] for key in methods]
    reference = case["reference"]
    last = max(len(track) for track in records) - 1
    strips, tags = [], []
    for j, key in enumerate(methods + ["METASET"]):
        ax = fig.add_subplot(top[j])
        is_reference = key == "METASET"
        frame = reference if is_reference else records[j][0]
        strips.append(ax.imshow(mask(frame), cmap=MONO, vmin=0, vmax=1, interpolation="nearest"))
        ax.set(xticks=[], yticks=[])
        for sp in ax.spines.values():
            sp.set_color(".3")
            sp.set_linewidth(.65)
        ax.set_title(NAMES.get(key, key), fontsize=12.5, pad=5)
        tags.append(ax.set_xlabel("", fontsize=10, labelpad=4, linespacing=1.15))
    ref_ratio = float(np.min(np.asarray(reference["moduli"]) / limits))
    tags[-1].set_text(f"{reference['cell']}  ·  library\n{reference['solid_pixels']/100:.2f}%  ·  {ratio_label(ref_ratio)}\nFeasible")
    axs = [fig.add_subplot(curves[j]) for j in range(2)]
    area = [[r["solid_pixels"] / 100 for r in track] for track in records]
    ratio = [[float(np.min(np.asarray(r["moduli"]) / limits)) for r in track] for track in records]
    lines = [[], []]
    dots = [[], []]
    for k, (ax, series, ylabel, ref) in enumerate(zip(axs, (ratio, area),
              ("Minimum stiffness ratio", "Solid area (%)"), (1, reference["solid_pixels"]/100))):
        chart(ax)
        for key in methods:
            s = TRACKS[key]
            ln, = ax.plot([], [], color=s["color"], ls=s["ls"], lw=1.8 if key == "M4-3" else 1.24)
            pt, = ax.plot([], [], linestyle="none", color=s["color"], marker=s["marker"],
                          ms=5.3 if key == "M4-3" else 4.5, mfc="white", mew=1)
            lines[k].append(ln)
            dots[k].append(pt)
        ax.set_xlim(0, last + .35)
        if k == 0:
            ax.set_ylim(-.06, max(2.15, max(max(row) for row in series) * 1.06))
        else:
            low = max(-2, min(min(row) for row in series) - 3)
            ax.set_ylim(low, min(104, max(max(row) for row in series) + 4))
        ax.set_xlabel("Design step", labelpad=2, fontsize=11)
        ax.set_ylabel(ylabel, labelpad=3, fontsize=11)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(labelsize=9)
        ax.axhline(ref, color=".53", linestyle=(0, (1, 2)), lw=1)
        ax.text(.985, ref, "Stiffness limit" if k == 0 else f"METASET  {ref:.2f}%",
                transform=ax.get_yaxis_transform(), va="bottom", ha="right", fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="none", pad=.6, alpha=.9))
    handles = [Line2D([], [], color=s["color"], ls=s["ls"], marker=s["marker"],
                      mfc="white", ms=4.7, lw=1.45) for s in TRACKS.values()]
    fig.legend(handles, [NAMES.get(k, k) for k in methods], ncol=6,
               loc="lower center", bbox_to_anchor=(.53, .018), fontsize=10,
               handlelength=3.0, columnspacing=2.3)
    geometries = [[mask(frame) for frame in track] for track in records]
    writer = FFMpegWriter(fps=fps, codec="libx264", metadata={"title": f"{task} lattice rollout"},
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart"])
    target = outdir / f"{task}_lattice_rollout.mp4"
    outdir.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(target), dpi=120):
        for tick in [0, *range(last + 1), last, last, last]:
            title.set_text(f"{task}    ·    Seed {case['seed']}    ·    Design step {tick}")
            focus = records[methods.index("M4-3")]
            pos = min(tick, len(focus)-1)
            event = move_label(focus[pos]) if tick < len(focus) else f"Stopped at step {pos}"
            note.set_text(f"M4, 3 layers: {event}.     Each cell reports solid area and minimum stiffness ratio.")
            for j, track in enumerate(records):
                end = min(tick, len(track) - 1)
                row = track[end]
                strips[j].set_data(geometries[j][end])
                state = "Feasible" if row["feasible"] else "Below criteria"
                when = f"Ended at {end}" if tick >= len(track) - 1 else f"Step {end}"
                tags[j].set_text(f"{when}\n{area[j][end]:.2f}%  ·  {ratio_label(ratio[j][end])}\n{state}")
                for i, vals in enumerate((ratio[j], area[j])):
                    lines[i][j].set_data(range(end + 1), vals[:end + 1])
                    dots[i][j].set_data([end], [vals[end]])
            writer.grab_frame(facecolor="white")
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("R035", "R068", "both"), default="both")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "out")
    parser.add_argument("--fps", type=int, default=2)
    args = parser.parse_args()
    cases = load_data()["cases"]
    for task, record in cases.items():
        if args.case in ("both", task):
            render(task, record, args.out, args.fps)
