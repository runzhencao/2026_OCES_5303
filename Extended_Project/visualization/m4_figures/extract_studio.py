"""Export the two OCES cases and the width-64 training traces on the Studio (stdout only).

Run inside the frozen periodic_dataset_20261123 study with the CALMIDE environment.
A local copy of the emitted JSON, compressed as evidence.json.gz, is sufficient
to draw every figure and replay each case without accessing the study again.
"""
import base64
import csv
import json
import sys
from pathlib import Path

import numpy as np


ATTEMPTS = Path("cases/v16_random_menu_24000/04_run/attempts")
FITS = Path("cases/m4_event_gnn/04_run/attempts/r01")
CATALOGUE = Path("cases/action_gnn_n100_full/04_run/attempts/lightmass_metaset_r01/summary.json")
ARMS = {"m1_l0": "M1", "m2_l0": "M2", "m3_l0": "M3", "m4_d2": "M4-2", "m4_d3": "M4-3", "simp": "SIMP"}


def fem_record(path, moduli, fraction):
    path = Path(path)
    mechanics = json.loads(path.read_text())
    assert mechanics["moduli"] == moduli and mechanics["grid"] == 200
    with np.load(path.with_name(mechanics["fields"]), allow_pickle=False) as archive:
        mask = archive["native_mask"]
    assert mask.dtype == bool and mask.shape == (100, 100)
    assert abs(mask.mean() - fraction) < 1e-6
    return dict(solid_pixels=int(mask.sum()), bits=base64.b64encode(np.packbits(mask).tobytes()).decode(),
                moduli=moduli, fem=str(path.resolve().relative_to(Path.cwd())),
                iterations=mechanics["iterations"], residual=mechanics["residual"])


def read_case(task, seed, library):
    arms = {}
    limits = None
    for arm, label in ARMS.items():
        run = "m12_fixed10_r01" if label in {"M1", "M2"} else "m4_pair24_r02"
        summary = ATTEMPTS / run / str(seed) / task / arm / "summary.json"
        original = json.loads(summary.read_text())
        if limits is None:
            limits = original["requirements"]
        assert original["requirements"] == limits
        frames = []
        for row in original["frames"]:
            obs = row["physics"]
            frame = fem_record(obs["fem"], obs["moduli"], obs["rho"])
            qualifies = obs["connected"] and all(v >= t for v, t in zip(obs["moduli"], limits))
            assert qualifies == obs["feasible"] and row["step"] == len(frames)
            frame.update(step=row["step"], feasible=obs["feasible"], connected=obs["connected"],
                         components=obs["components"], winding=obs["winding"], action=row.get("action"))
            frames.append(frame)
        arms[label] = dict(summary=str(summary), first=original["first_feasible"],
                           best=original["best_step"], stop=original["stop"], frames=frames)
    candidates = [row for row in library if row["complete"] and row["solid_components"] == 1
                  and all(v >= t for v, t in zip(row["moduli"], limits))]
    ref = min(candidates, key=lambda r: r["pixels"])
    catalogue = fem_record(ref["fem"], ref["moduli"], ref["pixels"] / 10000)
    catalogue.update(cell=ref["cell"], eligible=len(candidates), tested=len(library))
    return dict(seed=seed, limits=limits, arms=arms, reference=catalogue)


def training(depth):
    fit = FITS / f"fit_w64_d{depth}_r07"
    seal = json.loads((fit / "seal.json").read_text())
    config = json.loads((fit / "config.json").read_text())
    epochs = [json.loads(p.read_text()) for p in sorted(fit.glob("epoch_*.json"))]
    assert [row["epoch"] for row in epochs] == list(range(1, seal["epochs_run"] + 1))
    return dict(fit=str(fit), config=config, seal=seal, epochs=epochs)


def comparisons():
    runs = ("m12_fixed10_r01", "m4_fixed10_scorecard")
    panels = []
    for run in runs:
        with (ATTEMPTS / run / "paired_trajectories.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["arm"] in ARMS:
                    row["arm"] = ARMS[row["arm"]]
                    panels.append(row)
    assert len(panels) == len({(r["task"], r["seed"], r["arm"]) for r in panels}) == 1440
    return panels


if __name__ == "__main__":
    library = json.loads(CATALOGUE.read_text())["rows"]
    data = dict(study=str(Path.cwd()), native_shape=[100, 100], fem_grid=[200, 200],
                bit_encoding="Base64 of C-order np.packbits(native_mask), most-significant bit first",
                catalogue=str(CATALOGUE), comparisons=comparisons(),
                training={str(depth): training(depth) for depth in (2, 3)},
                cases={task: read_case(task, seed, library) for task, seed in
                       (("R068", 261128105), ("R035", 261128100))})
    json.dump(data, sys.stdout, separators=(",", ":"), allow_nan=False)
