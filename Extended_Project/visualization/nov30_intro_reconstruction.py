"""Render archived cell masks and core ownership in the recorded coordinates."""
from pathlib import Path

import numpy as np

from m4_figures.draw import cell, pixel_boundaries, plt, style

ROOT = Path(__file__).resolve().parent


def draw(name, records, zh):
    style(zh)
    fig, axes = plt.subplots(1, len(records), figsize=(7.1, 1.58))
    for ax, (label, mask, owner, detail) in zip(axes, records, strict=True):
        cell(ax, mask)
        if owner is not None:
            pixel_boundaries(ax, owner, "#dc9345", .45)
            pixel_boundaries(ax, mask, "#168793", .65)
        ax.set_title(label, fontsize=9, pad=3)
        ax.set_xlabel(detail, fontsize=8, labelpad=2)
    fig.subplots_adjust(left=.01, right=.99, bottom=.18, top=.85, wspace=.16)
    fig.savefig(ROOT / f"figures/{name}_{'zh' if zh else 'en'}.pdf", bbox_inches="tight")
    plt.close(fig)


def main(zh):
    with np.load(ROOT / 'data/random_P100_042.npz') as data:
        panels = [('目标' if zh else 'Target', data['target'], None, 'P100-042')]
        for step in (0, 24, 48, 70):
            panels.append((f'第 {step} 步' if zh else f'Step {step}', data[f'mask{step}'],
                           data[f'owner{step}'], f"IoU = {data['iou']:.3f}" if step == 70 else ''))
        draw('nov30_intro_reconstruction', panels, zh)
    with np.load(ROOT / 'data/matched_geometry_example.npz') as data:
        labels = ['起点 H' if zh else 'Start H', 'METASET', 'CNN', 'GNN\n训练种子 6912' if zh else 'GNN\nTraining seed 6912', 'SIMP',
                  '教师' if zh else 'Teacher']
        panels = []
        for i, label in enumerate(labels):
            mask = data[f'mask{i}']
            panels.append((label, mask, None, f'{100 * mask.mean():.2f}%'))
        draw('matched_geometry', panels, zh)


if __name__ == '__main__':
    main(True)
    main(False)
