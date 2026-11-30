"""Export private geometry and verified metrics from the frozen study."""
import argparse
import base64
import csv
import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=4096)
def geometry(path):
    if not path.is_file():
        return None
    mechanics = read(path)
    field = path.with_name(mechanics["fields"])
    if not field.is_file():
        return None
    with np.load(field, allow_pickle=False) as values:
        mask = values["native_mask"]
    if mask.shape != (100, 100) or mask.dtype != bool or mechanics["grid"] != 200:
        raise ValueError(f"Unexpected native grid in {field}")
    return int(mask.sum()), base64.b64encode(np.packbits(mask).tobytes()).decode()


def frame(step, physics):
    fraction = physics["rho"]
    native = geometry(Path(physics["fem"]))
    pixels = round(fraction * 10000)
    if native is not None and native[0] != pixels:
        raise ValueError(f"Geometry and material fraction disagree at {physics['fem']}")
    return [int(step), native[1] if native else None, pixels / 100,
            physics["moduli"], bool(physics["feasible"])]


def track(path, requirements, seed, task):
    doc = read(path)
    if int(doc["seed"]) != seed or doc["task"] != task or not np.allclose(
            doc["requirements"], requirements, rtol=1e-10, atol=0):
        raise ValueError(f"Mismatched benchmark pair at {path}")
    return {"stop": doc["stop"], "frames": [frame(row["step"], row["physics"])
                                           for row in doc["frames"]]}


def teacher_tracks(root, requirements):
    summary = read(root / "summary.json")
    initial = read(root / "initial.json")["fem"]
    selections = [(int(step.name.split("_")[-1]), step, read(step / "selections.json"))
                  for step in sorted(root.glob("step_*")) if (step / "selections.json").is_file()]

    @lru_cache(maxsize=None)
    def menu(path):
        return read(path)["candidates"]

    def observation(step, fem, limits):
        if fem["status"] != "verified" or fem["grid"] != 200:
            raise ValueError(f"Teacher path has an unresolved FEM result at step {step}")
        shape = fem["shape"]
        qualified = shape["connected"] and all(x >= y for x, y in zip(fem["moduli"], limits))
        return frame(step, dict(rho=shape["rho"], moduli=fem["moduli"],
                                fem=fem["fem_file"], feasible=qualified))

    tracks = {}
    for task, limits in requirements.items():
        frames = [observation(0, initial, limits)]
        for step, folder, choices in selections:
            choice = choices.get(task)
            if choice is not None and choice.get("selected") is not None:
                candidates = menu(folder / f"menu_{choice['menu']:02d}.json")
                frames.append(observation(step, candidates[choice["selected"]]["fem"], limits))
        tracks[task] = {"stop": summary[task]["stop"], "frames": frames}
    return tracks


def exploratory_tracks(study, output):
    source = study / "cases/free_voronoi_20261126/04_run/attempts/random_walk_fem_r01"
    for seed in range(261126, 261131):
        tracks = {}
        for cores in (16, 32, 64):
            path = source / f"v{cores}_s{seed}/labels.json"
            if not path.is_file():
                continue
            states = read(path)["states"]
            accepted = [r for r in states if r["status"] == "verified"
                        and (r["stage"] == "initial" or r["action_seed"] == 1)]
            frames = [frame(r["step"], dict(rho=r["solid_pixels"] / 10000, moduli=r["moduli"],
                                            fem=r["fem_file"], feasible=False))
                      for r in sorted(accepted, key=lambda r: r["step"])]
            if frames:
                tracks[f"{cores} cores"] = {"stop": "end of archived frames", "frames": frames}
        if tracks:
            write_json(output / f"random_{seed}.json.gz", {"task": "Exploratory random walk",
                        "mode": "random", "seed": seed, "tracks": tracks})


def write_json(path, data):
    with gzip.open(path, "wt", compresslevel=3) as handle:
        json.dump(data, handle, separators=(",", ":"), allow_nan=False)


def export(study, requirements_csv, output):
    attempts = study / "cases/v16_random_menu_24000/04_run/attempts"
    scaling = study / "cases/policy_scaling_fixed240/04_run/attempts/r01/test"
    catalogue = read(study / "cases/action_gnn_n100_full/04_run/attempts/lightmass_metaset_r01/summary.json")["rows"]
    with requirements_csv.open(newline="") as handle:
        requirements = {row["task"]: [float(row[key]) for key in ("Ex_min", "Ey_min", "Gxy_min")]
                        for row in csv.DictReader(handle)}
    if len(requirements) != 24:
        raise ValueError("Expected 24 fixed stiffness requirements")
    output.mkdir(parents=True, exist_ok=True)
    teachers = {}
    for seed in range(261128100, 261128110):
        root = study / f"n100_campaign/oces_teacher_native_r01/v16_s{seed}"
        if (root / "summary.json").is_file():
            teachers[seed] = teacher_tracks(root, requirements)
    inventory = {}
    for task, limits in requirements.items():
        reference = min((r for r in catalogue if r["complete"] and r["solid_components"] == 1
                         and all(x >= y for x, y in zip(r["moduli"], limits))),
                        key=lambda row: row["pixels"])
        reference_frame = frame(0, {"rho": reference["pixels"] / 10000, "fem": reference["fem"],
                                    "moduli": reference["moduli"], "feasible": True})
        for seed in range(261128100, 261128110):
            pairs = {}
            for name, source, arm in (
                ("SIMP", "m4_pair24_r02", "simp"), ("M1", "m12_fixed10_r01", "m1_l0"),
                ("M2", "m12_fixed10_r01", "m2_l0"), ("M3", "m4_pair24_r02", "m3_l0"),
                ("GNN · M4 2-layer", "m4_pair24_r02", "m4_d2"),
                ("GNN · M4 3-layer", "m4_pair24_r02", "m4_d3"),
            ):
                path = attempts / source / str(seed) / task / arm / "summary.json"
                if not path.is_file() and source == "m4_pair24_r02":
                    path = attempts / "m4_pair24_r01" / str(seed) / task / arm / "summary.json"
                if path.is_file():
                    pairs[name] = track(path, limits, seed, task)
            for name, model in (("CNN · full", "cnn_f16_s6910_snapshot_e34"),
                                ("CNN · quarter", "cnn_f04_s6910"),
                                ("GNN · full replicate B", "gnn64x2_f16_s6911"),
                                ("GNN · full replicate C", "gnn64x2_f16_s6912")):
                paths = list((scaling / model / str(seed) / task).glob("*/summary.json"))
                if len(paths) > 1:
                    raise ValueError(f"More than one rollout for {model}/{seed}/{task}")
                if paths:
                    pairs[name] = track(paths[0], limits, seed, task)
            if seed in teachers:
                pairs["Teacher · 8 candidates"] = teachers[seed][task]
            filename = f"{task}_{seed}.json.gz"
            write_json(output / filename, {"task": task, "seed": seed, "limits": limits, "tracks": pairs,
                                          "reference": {"name": reference["cell"], "frame": reference_frame}})
            inventory[filename] = {name: [len(t["frames"]), sum(r[1] is not None for r in t["frames"])]
                                   for name, t in pairs.items()}
        print(f"Exported {task}", flush=True)
    exploratory_tracks(study, output)
    (output / "index.json").write_text(json.dumps(inventory, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("requirements", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.study.resolve(), args.requirements, args.output)
