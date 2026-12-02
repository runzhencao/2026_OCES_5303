"""Draw the paired data-volume learning curves in the two report languages."""
import csv
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from m4_figures.draw import chart, plt, serialize, style, tr

SOURCE = Path(__file__).parent / "data" / "scaling_study.csv"
SEED_STYLES = (
    dict(color="#1565C0", marker="o", ls="-"),
    dict(color="#B71C1C", marker="^", ls="--"),
    dict(color="#525b65", marker="s", ls="-."),
)


def draw(rows, zh):
    style(zh)
    seeds = sorted({int(row["seed"]) for row in rows})
    menus = sorted({int(row["train_menus"]) for row in rows})
    data = {(int(row["seed"]), int(row["train_menus"])): row for row in rows}
    if len(seeds) != 3 or len(menus) != 5 or len(rows) != 15 or len(data) != 15:
        raise ValueError("Expected three independent fits at each of five training sizes")
    panels = [
        ("reference_wins", "Lighter than the library", "轻于参考库", "Cases out of 240", "算例数（共 240）"),
        ("common_mean_relative_saving_pct", "Material saving on 184 shared cases", "184 个共同算例的材料节省", "Saving relative to library (%)", "相对参考库的省料率（%）"),
        ("ever_feasible", "Reached feasibility", "沿途曾达标", "Cases out of 240", "算例数（共 240）"),
        ("terminal_feasible", "Feasible at termination", "终态仍达标", "Cases out of 240", "算例数（共 240）"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.25), sharex=True)
    fig.subplots_adjust(left=.112, right=.985, bottom=.235, top=.91, wspace=.38, hspace=.59)
    for i, (ax, panel) in enumerate(zip(axes.flat, panels)):
        key, en, cn, unit_en, unit_cn = panel
        chart(ax)
        ax.set_xscale("log", base=2)
        curves = np.array([[float(data[seed, n][key]) for n in menus] for seed in seeds])
        ax.plot(menus, curves.mean(axis=0), color="#252525", linewidth=2.15,
                marker="D", markersize=3.2, zorder=3)
        for values, settings in zip(curves, SEED_STYLES):
            ax.plot(menus, values, **settings, lw=1.15, markersize=4.1,
                    markerfacecolor="white", markeredgewidth=1, zorder=4)
        if key == "common_mean_relative_saving_pct":
            ax.axhline(0, color=".53", ls=":", lw=.8)
        ax.set_title(f"({chr(97+i)}) " + tr(zh, en, cn), fontsize=9.1, loc="left")
        ax.set_ylabel(tr(zh, unit_en, unit_cn), fontsize=8.5)
        ax.set_xticks(menus, labels=[f"{n:,}" for n in menus], fontsize=7.5)
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=(key != "common_mean_relative_saving_pct")))
        ax.margins(x=.055, y=.13)
    handles = [Line2D([], [], **spec, markerfacecolor="white", lw=1.15, markersize=4)
               for spec in SEED_STYLES]
    handles.append(Line2D([], [], lw=2.15, color="#252525", marker="D", markersize=3.2))
    fig.text(.5, .108, tr(zh, "Training menus (logarithmic axis)", "训练候选组数（对数坐标）"),
             ha="center", fontsize=9)
    labels = [tr(zh, f"Training seed {seed}", f"训练种子 {seed}") for seed in seeds]
    labels.append(tr(zh, "Three-seed mean", "三次训练均值"))
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.52, .007), ncol=4,
               columnspacing=1.1, handlelength=2.35)
    serialize(fig, "scaling", zh)


if __name__ == "__main__":
    with SOURCE.open() as stream:
        observations = list(csv.DictReader(stream))
    for chinese in (False, True):
        draw(observations, chinese)
