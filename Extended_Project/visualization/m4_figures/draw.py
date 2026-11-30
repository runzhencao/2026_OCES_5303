"""Redraw the bilingual static OCES figures from the compact frozen record."""
import base64
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.path import Path as GraphicsPath
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np


HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "figures"
LINE = {
    "M4-3": dict(color="#1565C0", lw=1.65, ls="-", zorder=4),
    "M4-2": dict(color="#B71C1C", lw=1.35, ls="--", zorder=3),
    "SIMP": dict(color="0.49", lw=1.14, ls="-.", zorder=2),
}
REF = dict(color="0.34", ls=(0, (1.1, 2.1)), lw=1.0, zorder=1)
SAMPLES = {"R068": (0, 6, 31, 32, 38, 43), "R035": (0, 6, 14, 15, 20, 27)}
STAGES = {
    "R068": [("Initial", "初态"), ("First feasible", "首次达标"), ("Lightest", "最轻达标"),
             ("Below limit", "跌破门槛"), ("Feasible again", "恢复达标"), ("Terminal", "终态")],
    "R035": [("Initial", "初态"), ("One direction", "单向贯通"), ("Both directions", "双向贯通"),
             ("First feasible", "首次达标"), ("Pores shrink", "孔隙缩小"), ("Terminal", "终态")],
}


def load_data():
    with gzip.open(HERE / "evidence.json.gz", "rt") as stream:
        return json.load(stream)


def tr(zh, english, chinese):
    return chinese if zh else english


def style(zh):
    fonts = ["Times New Roman", "DejaVu Serif"]
    if zh:
        source = Path.home() / "Library/Fonts/NotoSansSC.ttf"
        if source.exists():
            font_manager.fontManager.addfont(str(source))
            fonts = ["Times New Roman", font_manager.FontProperties(fname=source).get_name(), "DejaVu Serif"]
        else:
            fonts = ["Noto Sans SC", "Noto Sans CJK SC", "PingFang SC"] + fonts
    plt.rcParams.update({
        "font.family": fonts, "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
        "axes.linewidth": .55, "mathtext.fontset": "stix", "pdf.fonttype": 42,
        "axes.unicode_minus": False, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": .5,
        "ytick.major.width": .5, "xtick.major.size": 3, "ytick.major.size": 3,
        "legend.frameon": False, "legend.fontsize": 8,
    })


def mask(frame):
    bits = np.frombuffer(base64.b64decode(frame["bits"]), dtype=np.uint8)
    result = np.unpackbits(bits).reshape(100, 100)
    if result.sum() != frame["solid_pixels"]:
        raise ValueError("Native geometry and solid-pixel count disagree")
    return result


def fill_pixels(ax, rows, colour):
    """Fill each run of selected pixels with exact vector edges."""
    polygons = []
    for y, row in enumerate(rows):
        edges = np.flatnonzero(np.diff(np.r_[0, row, 0]))
        for left, right in edges.reshape(-1, 2):
            polygons.append([(left, y), (right, y), (right, y + 1), (left, y + 1), (left, y)])
    if polygons:
        codes = [GraphicsPath.MOVETO, GraphicsPath.LINETO, GraphicsPath.LINETO,
                 GraphicsPath.LINETO, GraphicsPath.CLOSEPOLY] * len(polygons)
        path = GraphicsPath(np.reshape(polygons, (-1, 2)), codes)
        ax.add_patch(PathPatch(path, facecolor=colour, edgecolor="none", linewidth=0, antialiased=False))


def spatial_axes(ax, shape):
    height, width = shape
    ax.set(xlim=(0, width), ylim=(height, 0), aspect="equal", xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set_linewidth(.55)
        sp.set_color("#526778")


def cell(ax, rows):
    fill_pixels(ax, rows, "#30383f")
    pixel_boundaries(ax, rows, "#168793", .54)
    spatial_axes(ax, rows.shape)


def chart(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.89", lw=.45)


def serialize(fig, name, zh):
    OUTPUT.mkdir(exist_ok=True)
    destination = OUTPUT / f"m4_{name}_{'zh' if zh else 'en'}.pdf"
    fig.savefig(destination, facecolor="white")
    plt.close(fig)
    print(destination.name)


def cell_introduction(cases, zh):
    record = cases["R068"]["arms"]["M4-3"]
    rows = mask(record["frames"][record["best"]])
    height, width = rows.shape
    fig = plt.figure(figsize=(5.45, 2.16))
    single = fig.add_axes([.04, .18, .38, .66])
    repeated = fig.add_axes([.48, .055, .48, .81])
    cell(single, rows)
    cell(repeated, np.tile(rows, (3, 3)))
    single.set_title(tr(zh, "One periodic cell", "单个周期单胞"), pad=4)
    repeated.set_title(tr(zh, "Repetition in both directions", "沿两个方向重复铺排"), pad=4)
    for colour, width_pt, line_style in (("white", 1.25, "-"), (".17", .72, (0, (3, 2.5)))):
        repeated.add_patch(Rectangle((width, height), width, height, fill=False, edgecolor=colour,
                                     linewidth=width_pt, linestyle=line_style))
    keys = [Patch(facecolor=colour, edgecolor="black", lw=.65) for colour in ("black", "white")]
    fig.legend(keys, [tr(zh, "Solid", "固体"), tr(zh, "Pore", "孔隙")], ncol=2, loc="center",
               bbox_to_anchor=(.23, .086), handlelength=1.08, handletextpad=.45, columnspacing=1.25)
    serialize(fig, "cell_intro", zh)


def pixel_boundaries(ax, labels, colour, linewidth):
    """Draw only edges separating unlike pixels in the archived coordinate system."""
    yy, xx = np.nonzero(labels[:, 1:] != labels[:, :-1])
    vertical = np.stack((np.column_stack((xx + 1, yy)), np.column_stack((xx + 1, yy + 1))), axis=1)
    yy, xx = np.nonzero(labels[1:] != labels[:-1])
    horizontal = np.stack((np.column_stack((xx, yy + 1)), np.column_stack((xx + 1, yy + 1))), axis=1)
    ax.add_collection(LineCollection(np.concatenate((vertical, horizontal)), colors=colour,
                                     linewidths=linewidth, zorder=3, capstyle="butt"))


def pressure(data, zh):
    owner = data["owner"]
    initial = data["parent_mask"]
    successor = data["child_mask"]
    before = data["pressure_before"]
    applied = data["pressure_applied"]
    gain = successor & ~initial
    loss = initial & ~successor
    if not np.array_equal(owner, data["q"].argmax(axis=0)):
        raise ValueError("Pressure regions disagree with the archived per-core occupations")

    fig = plt.figure(figsize=(7.12, 3.32))
    grid = fig.add_gridspec(1, 4, left=.022, right=.987, top=.83, bottom=.25,
                            width_ratios=(1, 1, 1, .68), wspace=.21)
    axes = [fig.add_subplot(grid[i]) for i in range(3)]
    zoom_grid = grid[3].subgridspec(2, 1, hspace=.60)
    blue, red = "#2764a4", "#c12b38"
    scale = Normalize(-.4, .4)
    cmap = LinearSegmentedColormap.from_list("core_bias", [blue, "#fafafa", red])
    for ax, bias, title in zip(axes[:2], (before, applied),
            (tr(zh, "Before", "施压前"), tr(zh, "Applied bias", "施加偏置"))):
        spatial_axes(ax, owner.shape)
        for value in np.unique(bias):
            fill_pixels(ax, bias[owner] == value, cmap(scale(value)))
        pixel_boundaries(ax, owner, ".57", .35)
        pixel_boundaries(ax, initial, ".12", .70)
        ax.set_title(title)
    axes[0].set_xlabel(tr(zh, "All 16 biases zero", "16 核偏置均为零"))
    axes[1].set_xlabel(tr(zh, "3 of 16 edited", "调节其中 3 核"))
    ax = axes[2]
    spatial_axes(ax, owner.shape)
    ax.set_title(tr(zh, "Wall displacement", "孔壁位移"))
    ax.set_xlabel(tr(zh, "Full cell", "完整单胞"))
    fill_pixels(ax, initial & successor, ".34")
    fill_pixels(ax, gain, red)
    fill_pixels(ax, loss, blue)
    for i, (x, y, colour, mark) in enumerate(((10, 54, red, "A"), (55, 10, blue, "B"))):
        n = 15
        ax.add_patch(Rectangle((x,y),n,n,fill=False,edgecolor="black",linewidth=.8))
        ax.text(x+n+1,y+2,mark,fontsize=8,bbox=dict(facecolor="white",edgecolor="none",pad=.4))
        detail = fig.add_subplot(zoom_grid[i])
        subset = np.s_[y:y+n, x:x+n]
        for field, shade in ((initial & successor,".34"), (gain,red),(loss,blue)):
            fill_pixels(detail, field[subset],shade)
        spatial_axes(detail,(n,n))
        detail.set_title(mark + tr(zh, "  ·  15 × 15", "  ·  15 × 15 格"),fontsize=8,pad=2)
    cax = fig.add_axes([.08,.135,.38,.035])
    cb = fig.colorbar(ScalarMappable(norm=scale,cmap=cmap), cax=cax,orientation="horizontal",ticks=[-.4,0,.4])
    cb.set_ticklabels(["−0.4","0","+0.4"])
    cb.solids.set_edgecolor("face")
    cb.set_label(tr(zh,"Applied pressure bias","施加的无量纲压力偏置"),labelpad=1)
    fig.legend([Patch(color=red),Patch(color=blue)],
               [tr(zh,f"Solid gained ({gain.sum()} pixels)",f"新增固体（{gain.sum()} 格）"),
                tr(zh,f"Solid lost ({loss.sum()} pixels)",f"移除固体（{loss.sum()} 格）")],
               loc="lower left",bbox_to_anchor=(.53,.06),fontsize=9)
    serialize(fig, "pressure", zh)


def random_examples(zh):
    with np.load(HERE / "random_cells.npz", allow_pickle=False) as record:
        fig, axes = plt.subplots(1,4,figsize=(6.75,2.05))
        fig.subplots_adjust(left=.025,right=.98,top=.84,bottom=.17,wspace=.13)
        cell(axes[0],record["target"])
        axes[0].set_title(tr(zh,"METASET target","METASET 目标"))
        axes[0].set_xlabel("P100-068")
        for ax, step in zip(axes[1:],(0,24,96)):
            cell(ax,record[f"step{step}"])
            ax.set_title(tr(zh,f"Step {step}",f"第 {step} 步"))
            ax.set_xlabel(f"IoU = {record[f'metrics{step}'][0]:.3f}")
        serialize(fig,"random_reconstruction",zh)

        fig, axes = plt.subplots(1,3,figsize=(6.35,2.17))
        fig.subplots_adjust(left=.025,right=.975,top=.84,bottom=.17,wspace=.15)
        for ax,n in zip(axes,(16,32,64)):
            mask = record[f"mask{n}"]
            spatial_axes(ax,mask.shape)
            fill_pixels(ax,mask,".21")
            pixel_boundaries(ax,record[f"owner{n}"],".63",.48)
            ax.set_title(tr(zh,f"{n} cores",f"{n} 个核"))
            ax.set_xlabel(tr(zh,f"{n//2} solid + {n//2} void",f"{n//2} 实核 + {n//2} 空核"))
        serialize(fig,"random_roots",zh)


def trajectory(task, case, zh):
    fig = plt.figure(figsize=(7.14, 3.17))
    # Distinct rows keep geometry captions clear of the two histories and their legend.
    outer = fig.add_gridspec(2, 1, height_ratios=(.91, 1.28),
                             left=.07, right=.99, bottom=.21, top=.92, hspace=.64)
    snapshots = outer[0].subgridspec(1, 6, wspace=.18)
    histories = outer[1].subgridspec(1, 2, wspace=.27)
    frames = case["arms"]["M4-3"]["frames"]
    for i, (step, names) in enumerate(zip(SAMPLES[task], STAGES[task])):
        ax = fig.add_subplot(snapshots[i])
        frame = frames[step]
        cell(ax, mask(frame))
        ax.set_title(tr(zh, f"Step {step}", f"第 {step} 步"), fontsize=9.1, pad=2)
        fraction = frame["solid_pixels"] / 100
        ax.set_xlabel(f"{tr(zh, *names)}\n{fraction:.2f}%", fontsize=8.2, labelpad=2, linespacing=1.0)

    strength, mass = [fig.add_subplot(histories[n]) for n in range(2)]
    limits = np.asarray(case["limits"])
    for label in LINE:
        track = case["arms"][label]["frames"]
        steps = [r["step"] for r in track]
        ratios = [np.min(np.asarray(r["moduli"]) / limits) for r in track]
        rhos = [r["solid_pixels"] / 100 for r in track]
        strength.plot(steps, ratios, **LINE[label])
        mass.plot(steps, rhos, **LINE[label])
        if label == "M4-3":
            sample = list(SAMPLES[task])
            for ax, values in ((strength, ratios), (mass, rhos)):
                ax.plot(sample, [values[s] for s in sample], "o", ms=3.25, mfc="white",
                        mec=LINE["M4-3"]["color"], mew=.8, zorder=6, clip_on=False)
    ref = case["reference"]["solid_pixels"] / 100
    strength.axhline(1, color=".53", ls=(0, (3, 3)), lw=.7)
    mass.axhline(ref, **REF)
    for ax in (strength, mass):
        chart(ax)
        ax.set_xlabel(tr(zh, "Design step", "设计步数"), labelpad=1.3)
        ax.set_xlim(-.5, max(len(case["arms"][i]["frames"]) for i in LINE) - .5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7, steps=[1, 2, 5, 10]))
    strength.set_ylabel(tr(zh, "Minimum stiffness ratio\n(limit = 1)", "最小刚度比\n（下限为 1）"), labelpad=2)
    strength.set_ylim(-.04, 2.05 if task == "R068" else 2.3)
    strength.set_yticks([0, .5, 1, 1.5, 2])
    mass.set_ylim((48, 86) if task == "R068" else (-2, 104))
    mass.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    mass.set_ylabel(tr(zh, "Solid area (%)", "固体面积率（%）"), labelpad=2)
    names = [tr(zh, "Three-layer graph network", "三层图网络"), tr(zh, "Two-layer graph network", "两层图网络"),
             tr(zh, "Density optimization", "密度拓扑优化"), tr(zh, "Library reference", "参考库用料")]
    handles = [Line2D([], [], **s) for s in LINE.values()] + [Line2D([], [], **REF)]
    fig.legend(handles, names, ncol=4, loc="lower center", bbox_to_anchor=(.5, .005),
               columnspacing=1.35, handlelength=2.35)
    serialize(fig, task.lower(), zh)


def comparison(data, zh):
    methods = ["M1", "M2", "M3", "M4-2", "M4-3", "SIMP"]
    seeds = sorted({int(r["seed"]) for r in data})
    index = {(int(row["seed"]), row["arm"], row["task"]): row for row in data}
    tasks = sorted({row["task"] for row in data})
    if (len(seeds), len(tasks), len(index)) != (10, 24, 1440):
        raise ValueError("Expected 24 paired tasks on ten roots for each of six methods")
    counts = np.zeros((3, len(seeds), len(methods)), dtype=int)
    for i, seed in enumerate(seeds):
        for j, name in enumerate(methods):
            for task in tasks:
                row = index[seed, name, task]
                counts[0, i, j] += bool(row["first_feasible"])
                counts[1, i, j] += row["terminal_feasible"] == "True"
                if row["best_fraction"]:
                    # Both geometries use 10,000 native pixels. Compare their integer areas.
                    counts[2, i, j] += round(float(row["best_fraction"]) * 10000) < round(float(row["metaset_fraction"]) * 10000)
    count_colors = LinearSegmentedColormap.from_list("counts", ["#f5faff", "#91bce4", "#123d70"])
    titles = [tr(zh, "Ever feasible", "沿途曾达标"), tr(zh, "Feasible at termination", "终态仍达标"),
              tr(zh, "Feasible and lighter than library", "达标且轻于参考库")]
    fig, axes = plt.subplots(1, 3, figsize=(7.12, 3.12), gridspec_kw=dict(wspace=.12))
    fig.subplots_adjust(left=.085, right=.995, top=.88, bottom=.15)
    labels = ["M1", "M2", "M3", tr(zh, "M4\n2-layer", "M4\n两层"), tr(zh, "M4\n3-layer", "M4\n三层"), tr(zh, "Density\nopt.", "密度\n优化")]
    for k, ax in enumerate(axes):
        mat = counts[k]
        for i in range(len(seeds)):
            for j in range(len(methods)):
                value = mat[i, j]
                color = count_colors(value / 24)
                brightness = .2126 * color[0] + .7152 * color[1] + .0722 * color[2]
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor=color,
                                           edgecolor="white", lw=.6))
                ax.text(j, i, str(value), ha="center", va="center", fontsize=8.3,
                        color="white" if brightness < .5 else ".10")
        for j, total in enumerate(mat.sum(axis=0)):
            ax.text(j, 10.12, str(total), ha="center", va="center", fontsize=8.1, fontweight="bold", fontfamily="Times New Roman")
        ax.axhline(9.6, color=".2", lw=.6)
        ax.set(xlim=(-.5, 5.5), ylim=(10.65, -.5), xticks=range(6), xticklabels=labels,
               yticks=[*range(10), 10.12])
        ax.set_yticklabels([*[str(i) for i in range(1, len(seeds) + 1)], tr(zh, "Total", "合计")] if k == 0 else [])
        if k == 0:
            ax.set_ylabel(tr(zh, "Starting cell (ascending seed)", "初态序号（按种子升序）"), labelpad=1)
        ax.set_title(titles[k], pad=5, fontsize=9.9)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=2, labelsize=7.8)
        ax.tick_params(axis="x", labelsize=7.2)
    serialize(fig, "comparison", zh)


def training(histories, zh):
    fig, axes = plt.subplots(2, 2, figsize=(7.12, 3.28))
    fig.subplots_adjust(left=.091, right=.987, top=.91, bottom=.20, wspace=.25, hspace=.60)
    titles = [tr(zh, "Training objective", "训练目标"),
              tr(zh, "Development-set first-choice feasibility", "开发集首选动作达标率"),
              tr(zh, "Extra stiffness shortfall on the development set", "开发集首选动作的额外刚度缺口"),
              tr(zh, "Extra material in feasible first choices", "开发集首选达标时的额外用料")]
    labels = [tr(zh, "Joint loss", "联合损失"), tr(zh, "Hit rate (%)", "命中率（%）"),
              tr(zh, "Mean extra shortfall", "平均额外缺口"), tr(zh, "Area (percentage points)", "面积率（百分点）")]
    for depth, record in histories.items():
        epochs = record["epochs"]
        xs = [x["epoch"] for x in epochs]
        dev = [x["dev"] for x in epochs]
        curves = [[x["train_loss"] for x in epochs],
                  [x["feasible_hits"] / x["feasible_available"] * 100 for x in dev],
                  [x["mean_deficit_regret"] for x in dev], [x["mean_excess_rho"] * 100 for x in dev]]
        selected = record["seal"]["best"]["epoch"]
        for ax, values in zip(axes.flat, curves):
            ax.plot(xs, values, **LINE[f"M4-{depth}"])
            ax.plot(selected, values[xs.index(selected)], marker="o", ms=3.8, mec=LINE[f"M4-{depth}"]["color"],
                    mew=.75, mfc="white", linestyle="none", zorder=6)
    for i, ax in enumerate(axes.flat):
        chart(ax)
        ax.axvline(23, color=".66", linewidth=.65, linestyle=":", zorder=1)
        ax.set(xlim=(.5, 35.5), xticks=[1, 10, 20, 30, 35], ylabel=labels[i])
        ax.set_title(titles[i], loc="left", fontsize=9.4, pad=3)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        if i >= 2:
            ax.set_xlabel(tr(zh, "Epoch", "训练轮次"), labelpad=1)
    handles = [Line2D([], [], **LINE[k]) for k in ["M4-2", "M4-3"]] + [
        Line2D([], [], color=".5", ls=":", marker="o", ms=4, mec=".1", mfc="white", lw=.65)]
    fig.legend(handles, [tr(zh, "Two-layer graph network", "两层图网络"), tr(zh, "Three-layer graph network", "三层图网络"),
                         tr(zh, "Selected epoch (23)", "选中轮次（23）")], ncol=3,
               loc="lower center", bbox_to_anchor=(.53, -.006), handlelength=2.8, columnspacing=2)
    serialize(fig, "training", zh)


def main():
    data = load_data()
    for zh in (False, True):
        style(zh)
        random_examples(zh)
        cell_introduction(data["cases"], zh)
        with np.load(HERE / "first_pressure.npz", allow_pickle=False) as first_pressure:
            pressure(first_pressure, zh)
        for task, case in data["cases"].items():
            trajectory(task, case, zh)
        comparison(data["comparisons"], zh)
        training(data["training"], zh)


if __name__ == "__main__":
    main()
