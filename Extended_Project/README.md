# OCES 5303 Extended Project · Periodic lattice design

[Open the notebook in Colab](https://colab.research.google.com/github/runzhencao/2026_OCES_5303/blob/main/Extended_Project/OCES5303_Extended_Project.ipynb) · [English report](reports/project_oces5303_21073359.pdf) · [中文对照报告](reports/project_oces5303_21073359_zh.pdf)

The project asks whether a policy can choose local changes that preserve a connected load path, meet three stiffness requirements, and reduce material. The companion regenerates the report's archived comparisons and replays under the recorded conditions. It loads the selected policy checkpoints and runs inference on real, frozen candidate menus supplied separately. It does not rerun the original physical solver, model fitting or finite-element benchmarks.

## Run the companion

1. Obtain `OCES5303_extended_inputs.zip` from the data owner. Copy it to the Colab runtime directory, or sign in to the Google Drive account with access to `MyDrive/CALMIDE/Data/Lattice/OCES5303_Extended_Project`. The runtime prompts for Drive access when the archive is absent locally.
2. Open the notebook in a Python CPU runtime and choose **Runtime → Run all**. It clones this repository if needed. With a local checkout, set `OCES_PROJECT_CODE` to this directory and `OCES_INPUTS_ZIP` to the archive path. Local requirements are in [requirements.txt](requirements.txt); the MP4 renderer uses FFmpeg.
3. Open `oces5303_extended_results` to see the regenerated PDF figures, table fragments, R035/R068 trajectory videos, checkpoint inference results and program logs. The visualization manifest identifies any script whose source observations are unavailable.

The raw training shards, per-case data, frozen candidate inputs and notebook data payload are supplied separately under controlled access. The GitHub checkout alone supports reading the reports, inspecting the code and weights, and testing checkpoint loading. The figures require the evidence archive. The extended solver-teacher comparison requires the completed teacher records for the full panel. When those records are absent, the visualization manifest identifies the missing input.

## Models, records and source

- [Checkpoint manifest](weights/manifest.json) identifies the selected weights, architecture, and SHA-256 for every entry. SIMP, the solver teacher and catalogue retrieval do not have learned weights.
- [Detailed research report](reports/M1-M4_研究备查.md) documents data sources, partitions, test cases and numerical results. [Evidence and analysis notes](reports/M1-M4_课程报告论证与证据.md) record the hypotheses and how the comparisons were assembled.
- [Training records](reports/training_logs) preserve selected epochs and available aggregate metrics. [Visualization source](visualization) contains the report's original scripts, run in a temporary output directory by the companion.

The MECH 6910Y group project supplied the underlying periodic-lattice observations and design trajectories. The accompanying reports distinguish those shared observations from the OCES 5303 analyses.
