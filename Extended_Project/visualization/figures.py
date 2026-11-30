"""Draw bilingual OCES figures from the frozen N100 report extracts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUT = HERE / "figures"
PARTITIONS = ("s16v2", "s64v2", "s16v16", "s64v16")


def cell(ax, mask):
    ax.imshow(mask, cmap=ListedColormap(["white", ".28"]), vmin=0, vmax=1,
              interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(".45")
        spine.set_linewidth(.6)


def save(fig, name, lang):
    fig.savefig(OUTPUT / f"{name}_{lang}.pdf", bbox_inches="tight", pad_inches=.045)
    plt.close(fig)


def reconstruction(geometry, lang):
    zh = lang == "zh"
    fig, axes = plt.subplots(1, 4, figsize=(6.2, 1.72), layout="constrained")
    cell(axes[0], geometry["target"])
    axes[0].set_title("目标单胞" if zh else "Target cell")
    for ax, step, mask, iou in zip(axes[1:], (0, 14, 29), geometry["reconstruction"], geometry["iou"]):
        cell(ax, mask)
        ax.set_title(f"第 {step} 步" if zh else f"Step {step}")
        ax.set_xlabel(("孔隙重叠 " if zh else "Pore overlap ") + f"{iou:.3f}")
    save(fig, "reconstruction", lang)


def partitions(geometry, lang):
    fig, axes = plt.subplots(2, 4, figsize=(6.35, 3.12), layout="constrained")
    for col, (key, (solid, void)) in enumerate(zip(PARTITIONS, ((16, 2), (64, 2), (16, 16), (64, 16)))):
        initial = geometry["initial_solid"]
        owner = geometry[key+"_ids"]
        edges = (owner != np.roll(owner, 1, axis=0)) | (owner != np.roll(owner, 1, axis=1))
        colors = np.where(initial, .35, 1.)
        colors[edges] = np.where(initial[edges], .72, .58)
        ax = axes[0,col]
        cell(ax, initial)
        ax.images[0].remove()
        ax.imshow(colors, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        title = f"{solid} 个实核，{void} 个空核" if lang == "zh" else f"{solid} solid, {void} void cores"
        ax.set_title(title, fontsize=9)
        end = geometry[key+"_end"]
        cell(axes[1,col], end)
        axes[1,col].set_xlabel(("固体 " if lang == "zh" else "Solid ") + f"{end.mean():.2%}")
    axes[0,0].set_ylabel("初态" if lang=="zh" else "Initial")
    axes[1,0].set_ylabel("第 32 步" if lang=="zh" else "Step 32")
    save(fig, "partitions", lang)


def core_neighbourhood(geometry, lang):
    owner = geometry["graph_owner"]
    centre = int(owner[(owner.shape[0]-1)//2, (owner.shape[1]-1)//2])
    neighbours = {core: set() for core in np.unique(owner)}
    boundary = np.zeros(owner.shape, dtype=bool)
    for axis in (0, 1):
        shifted = np.roll(owner, -1, axis=axis)
        changed = owner != shifted
        boundary |= changed
        for left, right in np.unique(np.column_stack((owner[changed], shifted[changed])), axis=0):
            neighbours[left].add(right)
            neighbours[right].add(left)
    first = neighbours[centre]
    second = set.union(*(neighbours[i] for i in first)) - first - {centre}
    fig, axes = plt.subplots(1, 3, figsize=(5.7, 1.8), layout="constrained")
    cell(axes[0], geometry["graph_material"])
    axes[0].set_title("当前单胞" if lang == "zh" else "Current cell")
    for hop, ax in enumerate(axes[1:], start=1):
        shade = np.ones(owner.shape)
        if hop == 2:
            shade[np.isin(owner, list(second))] = .76
        shade[np.isin(owner, list(first))] = .46
        shade[owner == centre] = .10
        shade[boundary] = np.minimum(shade[boundary], .80)
        ax.imshow(shade, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        count = len(first) if hop == 1 else len(second)
        if hop == 1:
            title = f"直接接触的 {count} 个核" if lang == "zh" else f"{count} cores in direct contact"
        else:
            title = f"再经一核可达的 {count} 个核" if lang == "zh" else f"{count} more via one neighbour"
        ax.set_title(title)
    save(fig, "n100_contacts", lang)


def training(data, lang):
    zh = lang=="zh"
    history = data["history"]
    ep = np.array([r["epoch"] for r in history])
    tr = np.array([r["loss"] for r in history])
    val = np.array([r["validation_loss"] for r in history])
    best = int(ep[val.argmin()])
    fig, axes = plt.subplots(1,2,figsize=(6.38,2.10),layout="constrained")
    for i,(ax,limit) in enumerate(zip(axes,(40,ep[-1]))):
        ids = ep<=limit
        ax.plot(ep[ids],tr[ids],color=".17",lw=1.25,label="训练" if zh else "Training")
        ax.plot(ep[ids],val[ids],color=".40",lw=1.15,ls="--",label="验证" if zh else "Validation")
        ax.plot(best,val.min(),"o",mec=".1",mfc="white",ms=5,zorder=5)
        ax.set(xlabel="训练轮次" if zh else "Epoch",xlim=(0,limit+1))
        ax.set_title(("前 40 轮" if zh else "First 40 epochs") if i==0 else ("完整训练" if zh else "Full fit"))
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",color=".90",lw=.55)
    axes[0].set_ylabel("联合损失" if zh else "Joint loss")
    axes[1].legend(loc="upper left",frameon=False)
    save(fig, "n100_fit", lang)


def trajectories(data,lang):
    zh=lang=="zh"
    fig,axes=plt.subplots(2,4,figsize=(6.35,3.35),layout="constrained")
    for row,kind in enumerate(("horizontal_load","relaxed")):
        trace=data["replay"][kind]
        for col,step in enumerate((1,5,7,8)):
            ax=axes[row,col]
            item=trace[step-1]
            mask=np.unpackbits(np.frombuffer(bytes.fromhex(item["mask"]),dtype=np.uint8)).reshape(100,100)
            if mask.sum()!=item["solid_pixels"]:
                raise ValueError(f"geometry and mass disagree in {kind}, step {step}")
            cell(ax,mask)
            if row==0:
                ax.set_title(f"第 {step} 步" if zh else f"Step {step}")
            ax.set_xlabel(f"{mask.mean():.2%}  ·  "+(("通过" if zh else "pass") if item["feasible"] else ("未通过" if zh else "fail")),fontsize=8)
        axes[row,0].set_ylabel((("偏横拉" if zh else "Horizontal") if row==0 else ("宽松" if zh else "Relaxed")))
    save(fig,"n100_replay",lang)


def set_language_style(lang):
    if lang == "zh":
        font = Path.home() / "Library/Fonts/NotoSansSC.ttf"
        font_manager.fontManager.addfont(font)
        family = font_manager.FontProperties(fname=font).get_name()
    else:
        family = "Times New Roman"
    plt.rcParams.update({"font.family": family, "font.size": 9, "axes.titlesize": 10,
                         "axes.labelsize": 9, "legend.fontsize": 8, "axes.linewidth": .7,
                         "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.unicode_minus": False})


def main():
    OUTPUT.mkdir(exist_ok=True)
    data=json.loads((DATA/"n100_results.json").read_text())
    with np.load(DATA/"n100_geometries.npz") as geo:
        for lang in ("en","zh"):
            set_language_style(lang)
            reconstruction(geo,lang)
            partitions(geo,lang)
            core_neighbourhood(geo, lang)
            training(data,lang)
            trajectories(data,lang)


if __name__=="__main__":
    main()
