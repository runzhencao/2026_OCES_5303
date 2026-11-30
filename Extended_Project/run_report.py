"""Run the report's existing figure/table scripts on a supplied evidence archive."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import pandas as pd

PACKAGE = Path(__file__).resolve().parent
SCRIPTS = (
    "figures.py", "m4_figures/draw.py", "scaling_figures.py", "benchmark_tables.py",
    "nov30_intro_reconstruction.py", "stiffness_panel.py", "capacity_results.py",
)
MATCHED_INPUTS = ("nov30_teacher_cases.csv", "nov30_model_cnn_full_cases.csv")


def prepare(archive, output):
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zipped:
        for member in zipped.infolist():
            if not (inputs / member.filename).resolve().is_relative_to(inputs.resolve()):
                raise ValueError(f"Unsafe archive member: {member.filename}")
        zipped.extractall(inputs)
    return inputs


def render(inputs, output):
    stage = output / "visualization"
    shutil.copytree(PACKAGE / "visualization", stage, dirs_exist_ok=True)
    shutil.copytree(inputs / "visualization", stage, dirs_exist_ok=True)
    panel_inputs = ("random_P100_042.npz", "matched_geometry_example.npz")
    redraw_panels = all((inputs / "visualization/data" / name).is_file() for name in panel_inputs)
    if not redraw_panels:
        # Older input archives lack the selected core fields and matched masks.
        # Use the published panels at their original vector resolution.
        shutil.copytree(PACKAGE / "reports/figures", stage / "figures", dirs_exist_ok=True)
        print("Using published reconstruction and matched-cell panels for this archive.")
    home = output / "render_home"
    home.mkdir(exist_ok=True)
    if (inputs / "fonts/NotoSansSC.ttf").is_file():
        fonts = home / "Library/Fonts"
        fonts.mkdir(parents=True, exist_ok=True)
        shutil.copy2(inputs / "fonts/NotoSansSC.ttf", fonts)
    env = dict(os.environ, HOME=str(home), MPLBACKEND="Agg", MPLCONFIGDIR=str(home / "matplotlib"))
    log_dir = output / "render_logs"
    log_dir.mkdir(exist_ok=True)
    jobs = [(s, []) for s in SCRIPTS if redraw_panels or s != "nov30_intro_reconstruction.py"]
    missing = [name for name in MATCHED_INPUTS if not (stage / "data" / name).is_file()]
    if not missing:
        jobs.append(("matched_benchmark.py", []))
    jobs.append(("m4_figures/replay.py", ["--case", "both", "--out", str(output / "videos")]))
    for script, args in jobs:
        with (log_dir / (Path(script).stem + ".log")).open("w") as log:
            result = subprocess.run([sys.executable, str(stage / script), *args],
                                    cwd=stage, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{script} failed; see {log.name}")
    manifest = {
        "ran": [s for s, _ in jobs],
        "selected_geometry_panels": "redrawn from masks" if redraw_panels else "published PDF panels",
        "missing_for_matched_benchmark": missing,
        "figures": sorted(str(p.relative_to(output)) for p in (stage / "figures").glob("*.pdf")),
        "tables": sorted(str(p.relative_to(output)) for p in stage.glob("*.tex")),
        "videos": sorted(str(p.relative_to(output)) for p in (output / "videos").glob("*.mp4")),
    }
    (output / "visualization_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def comparison_tables(inputs):
    data = inputs / "visualization/data"
    matched = pd.read_csv(data / "cnn_gnn_quarter_matched.csv")
    common = matched.dropna(subset=["cnn_best_pixels", "gnn_best_pixels"])
    assert len(matched) == 240 and len(common) == 231
    comparison = {}
    for name in ("cnn", "gnn"):
        best = matched[f"{name}_best_pixels"]
        common_excess = 100 * (common[f"{name}_best_pixels"] / common["reference_pixels"] - 1)
        comparison[name.upper()] = {
            "ever": best.notna().sum(), "end": matched[f"{name}_end_feasible"].sum(),
            "library_wins": best.lt(matched.reference_pixels).sum(),
            "mean_excess_percent": common_excess.mean(),
        }
    table = pd.DataFrame(comparison).T
    assert tuple(table.library_wins) == (7, 11)
    c, g = common.cnn_best_pixels, common.gnn_best_pixels
    assert (int(c.lt(g).sum()), int(g.lt(c).sum()), int(c.eq(g).sum())) == (106, 120, 5)

    cases = pd.read_csv(data / "scaling_cases.csv").query("experiment == 'post_training'")
    pair = cases.pivot(index=["task", "root_seed"], columns="arm", values="best_solid_pixels").dropna()
    assert len(pair) == 225
    ref = cases.groupby(["task", "root_seed"]).reference_solid_pixels.first()
    excess = (100 * (pair.div(ref, axis="index") - 1)).mean().rename("mean_excess_percent")
    assert excess.round(2).tolist() == [11.65, 11.20, 10.34, 9.26]
    return table, excess


def supplementary_tables(inputs):
    data = inputs / "visualization/data"
    core = pd.read_csv(data / "core_count_cases.csv")
    core["best_solid_percent"] = 100 * core.best_fraction
    core_results = core.pivot(index=["seed", "task"], columns="cores",
                              values=["first_feasible", "best_solid_percent"])

    full_cnn = pd.read_csv(data / "nov30_model_cnn_full_cases.csv")
    reference = pd.read_csv(data / "benchmark_m4_240.csv").groupby("task").metaset_fraction.first()
    cnn_results = pd.DataFrame([{
        "trajectories": len(full_cnn), "ever": full_cnn.best_fraction.notna().sum(),
        "end": full_cnn.terminal_feasible.sum(),
        "library_wins": full_cnn.best_fraction.lt(full_cnn.task.map(reference)).sum(),
    }], index=["Full CNN"])

    widths = pd.read_csv(data / "gnn_width_quarter_cases.csv")
    baseline = pd.read_csv(data / "scaling_cases.csv").query(
        "experiment == 'volume' and fraction_sixteenths == 4 and seed == 6910 and arm == 'gnn64x2'")
    rows = []
    for config, variant in widths.groupby("config"):
        group = variant.merge(baseline, left_on=["initial_seed", "task"], right_on=["root_seed", "task"],
                              suffixes=("_variant", "_64x2"), validate="one_to_one")
        for model, suffix in ((config, "variant"), ("gnn64x2_f04_s6910", "64x2")):
            best = group[f"best_solid_pixels_{suffix}"]
            rows.append({"comparison": config, "model": model, "trajectories": len(group),
                         "ever": best.notna().sum(), "end": group[f"terminal_feasible_{suffix}"].sum(),
                         "library_wins": best.lt(group.reference_solid_pixels).sum()})
    return core_results, cnn_results, pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    source = prepare(args.archive, output)
    for result in comparison_tables(source):
        print(result.round(4).to_string())
    print(json.dumps(render(source, output), indent=2))
