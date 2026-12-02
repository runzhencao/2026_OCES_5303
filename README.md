# 2026 OCES 5303

This repository contains two assignments on coastal prokaryotic abundance and an extended project on lightweight, stiffness-constrained lattices by Runzhen Cao.

| Coursework | Report | Reproduce |
| --- | --- | --- |
| 1: regression, validation and seasonal references | [Notebook](Assignment_1/ass1_oces5303_21073359.ipynb) | [Open in Colab](https://colab.research.google.com/github/runzhencao/2026_OCES_5303/blob/submission-v2/Assignment_1/ass1_oces5303_21073359.ipynb) |
| 2: neural capacity, autoencoders and scale sensitivity | [Notebook](Assignment_2/ass2_oces5303_21073359.ipynb) | [Open in Colab](https://colab.research.google.com/github/runzhencao/2026_OCES_5303/blob/submission-v2/Assignment_2/ass2_oces5303_21073359.ipynb) |
| Extended project: lightweight lattice design | [English report](Extended_Project/reports/project_oces5303_21073359.pdf) | [Open in Colab](https://colab.research.google.com/github/runzhencao/2026_OCES_5303/blob/main/Extended_Project/OCES5303_Extended_Project.ipynb) |

Each assignment directory contains its sources, report and data. Open a notebook in Colab, use a Python CPU runtime, and select **Runtime → Run all**. Assignment 1 fits its analyses from data. Assignment 2 recalculates the archived experiment's metrics and figures and trains four fresh CPU examples; full search and scale-experiment retraining are separate optional switches. This distinction is documented in the Assignment 2 report.

The course table was supplied in [Julian Mak's course materials](https://raw.githubusercontent.com/julianmak/OCES4303_ML_ocean/refs/heads/main/PIDweekly_env_data.txt). Measurement definitions and method references are attributed within each report. The reports describe exploratory analyses of one 151-observation record. AI assistance is disclosed in the notebooks.

The tagged release `submission-v2` fixes the source for Assignments 1 and 2. Read each assignment's README for dependencies, training scope and numerical reproducibility limits.

## Assignment runtime checks

On 2 November 2026, the final `submission-v2` Assignment 2 notebook completed all 13 code cells in a fresh Google Colab CPU runtime (Python 3.13.18, PyTorch 2.11.0+cpu). The remote course table matched the frozen data; metric assertions passed, five figures and the scale table were regenerated, and four CPU examples were fitted. See the [runtime record](validation/colab_hw2_2026-11-02.json). The optional full search and 189-fit scale retraining were disabled. Both notebooks also completed fresh local-kernel execution.

Assignment 1 also completed all 17 code cells in Google Colab, including fresh model fitting and seven plots. Its notebook is identical in the two release tags; see the [Assignment 1 record](validation/colab_hw1_2026-11-02.json). Download the executed English notebooks from the [final release](https://github.com/runzhencao/2026_OCES_5303/releases/tag/submission-v2).

## Extended Project

[Run the report companion in Colab](https://colab.research.google.com/github/runzhencao/2026_OCES_5303/blob/main/Extended_Project/OCES5303_Extended_Project.ipynb). Follow the English report in order. Sections 2–4 cover the unit cell, the training examples and inference with the released networks. Sections 5.1–5.8 reproduce the reported comparisons from published records, including METASET retrieval, paired design outcomes and trajectory animations. Section 5.3 also runs a fresh SIMP optimization for R068 or R035. The original neural training corpus is archived separately.

[Periodic lattice design](Extended_Project/README.md) contains the course reports, all 41 report checkpoints, training records and Colab companion. The [reproduction inputs](Extended_Project/inputs/) include encoded candidate menus and the 240 matched trajectory comparisons. The single project notebook loads these files from GitHub. Section 4 includes per-layer weight analysis and forward inference, and Section 5 follows the eight results subsections of the report.

Select **Runtime → Run all** with a CPU or GPU. All 32 code cells ran locally on an Apple M2 Pro. A separate CPU run reproduced the R035 SIMP outcome. [Local validation record](validation/extended_project_local_2026-12-02.json).

**R068 · Successful lightweight design (start 261128105).** The lightest feasible three-layer M4 cell uses 59.38% solid, compared with 60.21% for SIMP and 70.08% for the lightest eligible METASET cell. [Watch R068](Extended_Project/replays/R068_lattice_rollout.mp4).

**R035 · Failure to save material (start 261128100).** The three-layer M4 meets the stiffness limits, but its lightest feasible cell uses 86.95% solid against 70.88% for METASET. It finishes at 99.20% solid. SIMP never reaches feasibility. [Watch R035](Extended_Project/replays/R035_lattice_rollout.mp4).
