# 2026 OCES 5303

Coursework by Cao Runzhen: environmental regression and neural-network estimation of coastal prokaryotic abundance.

| Assignment | Executed English report | Reproduce |
| --- | --- | --- |
| 1: regression, validation and seasonal references | [Notebook](Assignment_1/ass1_oces5303_21073359.ipynb) | [Open in Colab](https://colab.research.google.com/github/runzhencao/2026_OCES_5303/blob/submission-v2/Assignment_1/ass1_oces5303_21073359.ipynb) |
| 2: neural capacity, autoencoders and scale sensitivity | [Notebook](Assignment_2/ass2_oces5303_21073359.ipynb) | [Open in Colab](https://colab.research.google.com/github/runzhencao/2026_OCES_5303/blob/submission-v2/Assignment_2/ass2_oces5303_21073359.ipynb) |

Each assignment directory contains its sources, report and data. Open a notebook in Colab, use a Python CPU runtime, and select **Runtime → Run all**. Assignment 1 fits its analyses from data. Assignment 2 recalculates the archived experiment's metrics and figures and trains four fresh CPU examples; full search and scale-experiment retraining are separate optional switches. This distinction is documented in the Assignment 2 report.

The course table was supplied in [Julian Mak's course materials](https://raw.githubusercontent.com/julianmak/OCES4303_ML_ocean/refs/heads/main/PIDweekly_env_data.txt). Measurement definitions and method references are attributed within each report. The reports describe exploratory analyses of one 151-observation record. AI assistance is disclosed in the notebooks.

The tagged release `submission-v2` fixes the reproduction source. Read each assignment's README for dependencies, training scope and numerical reproducibility limits.

## Verified execution

On 2 November 2026, the final `submission-v2` Assignment 2 notebook completed all 13 code cells in a fresh Google Colab CPU runtime (Python 3.13.18, PyTorch 2.11.0+cpu). The remote course table matched the frozen data; metric assertions passed, five figures and the scale table were regenerated, and four CPU examples were fitted. See the [runtime record](validation/colab_hw2_2026-11-02.json). The optional full search and 189-fit scale retraining were disabled. Both notebooks also completed fresh local-kernel execution.

Assignment 1 also completed all 17 code cells in Google Colab, including fresh model fitting and seven plots. Its notebook is identical in the two release tags; see the [Assignment 1 record](validation/colab_hw1_2026-11-02.json). Download the executed English notebooks from the [final release](https://github.com/runzhencao/2026_OCES_5303/releases/tag/submission-v2).

## Extended Project

[Run the report companion in Colab](https://colab.research.google.com/github/runzhencao/2026_OCES_5303/blob/main/Extended_Project/OCES5303_Extended_Project.ipynb). Retrieve the lightest qualifying METASET cell for each demand, score edits with GNNs and CNNs, reproduce the 240-task comparison in Table 7, and run a fresh GPU SIMP optimization from the R068 or R035 starting density.

[Periodic lattice design](Extended_Project/README.md) contains the course reports, all 41 report checkpoints, training records and Colab companion. The [reproduction inputs](Extended_Project/inputs/) include encoded candidate menus and the 240 matched trajectory comparisons. Both project notebooks run from GitHub without Drive.

[Run the public checkpoint analysis in Colab](https://colab.research.google.com/github/runzhencao/2026_OCES_5303/blob/main/Extended_Project/Lattice_checkpoint_analysis.ipynb) to inspect all 41 published GNN and CNN checkpoints on GPU, score recorded candidate menus and generate playable MP4s for two recorded designs across six methods. Select a GPU and run all cells.

**R068 · Successful lightweight design (start 261128105).** The lightest feasible three-layer M4 cell uses 59.38% solid, compared with 60.21% for SIMP and 70.08% for the lightest eligible METASET cell. [Watch R068](Extended_Project/replays/R068_lattice_rollout.mp4).

**R035 · Failure to save material (start 261128100).** The three-layer M4 meets the stiffness limits, but its lightest feasible cell uses 86.95% solid against 70.88% for METASET. It finishes at 99.20% solid. SIMP never reaches feasibility. [Watch R035](Extended_Project/replays/R035_lattice_rollout.mp4).
