"""Draw the accepted S100-007 reconstruction used by the Chinese report.

The report-local NPZ is a minimal extract of the authoritative target,
accepted trajectory and acceptance record kept by the 2026_MECH_6910Y report.
Its embedded source fields retain the exact evidence and rule paths.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from m4_figures.draw import style


SOURCE = Path(__file__).resolve().parent / "data" / "nov30_intro_reconstruction.npz"
OUTPUT = Path(__file__).resolve().parent / "figures" / "nov30_intro_reconstruction_zh.pdf"


def pore_iou(target_solid: np.ndarray, actual_solid: np.ndarray) -> float:
    target_void = ~target_solid
    actual_void = ~actual_solid
    return np.count_nonzero(target_void & actual_void) / np.count_nonzero(target_void | actual_void)


def main() -> None:
    evidence = np.load(SOURCE)
    target = evidence["target"].astype(bool)
    accepted = evidence["accepted"].astype(bool)
    steps = (0, 3, 6, 19)

    style(True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 9,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )
    fig, axes = plt.subplots(1, 5, figsize=(6.8, 1.63))
    panels = [("目标", target)] + [(f"第 {step} 步", accepted[step]) for step in steps]
    for axis, (title, mask) in zip(axes, panels, strict=True):
        axis.imshow(mask, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        axis.set_title(title, pad=3)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color("0.35")
            spine.set_linewidth(0.55)
    axes[-1].set_xlabel(f"孔隙 IoU = {pore_iou(target, accepted[-1]):.3f}", labelpad=3)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.83, bottom=0.18, wspace=0.12)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
