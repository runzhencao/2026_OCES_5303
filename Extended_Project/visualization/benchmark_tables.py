"""Rebuild the two bilingual benchmark tables from the archived trajectories."""
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = ("SIMP", "M1", "M2", "M3", "M4-64x2", "M4-64x3")
NAMES = {"M4-64x2": r"M4 $64\times2$", "M4-64x3": r"M4 $64\times3$"}


def area_pixels(value):
    return round(float(value) * 10_000)


def build_tables():
    groups = defaultdict(dict)
    with (ROOT / "data/benchmark_m4_240.csv").open() as source:
        for row in csv.DictReader(source):
            key = row["seed"], row["task"]
            group = groups[row["arm"]]
            if key in group:
                raise ValueError(f"Duplicate trajectory {key}")
            group[key] = row
    keys = set(groups["M1"])
    with (ROOT / "data/benchmark_requirements.csv").open() as source:
        fields = ("Ex_min", "Ey_min", "Gxy_min")
        bounds = {row["task"]: tuple(float(row[f]) for f in fields) for row in csv.DictReader(source)}
    if set(bounds) != {task for _, task in keys}:
        raise ValueError("The published bounds must match the evaluated demands")
    tasks = sorted(bounds, key=bounds.get)
    seeds = sorted({seed for seed, _ in keys})
    if len(tasks) != 24 or len(seeds) != 10 or len(keys) != 240 or any(set(groups[arm]) != keys for arm in ARMS):
        raise ValueError("Expected all 24 demands and ten matched starts for every policy")
    overview, by_task = [], []
    for arm in ARMS:
        rows = groups[arm].values()
        feasible = [row for row in rows if row["first_feasible"]]
        early = sum(int(row["first_feasible"]) <= 24 for row in feasible)
        end = sum(row["terminal_feasible"] == "True" for row in rows)
        solid_ends = sum(
            r["terminal_feasible"] == "True" and area_pixels(r["terminal_fraction"]) == 10_000
            for r in rows
        )
        wins = sum(area_pixels(r["best_fraction"]) < area_pixels(r["metaset_fraction"]) for r in feasible)
        stopped = sum("unresolved" in r["stop"] for r in rows)
        overview.append(f"{NAMES.get(arm, arm)} & {early} & {len(feasible)} & {end} & {solid_ends} & {wins} & {stopped} " + r"\\")
    for task in tasks:
        reference = {area_pixels(groups[arm][seed, task]["metaset_fraction"]) for seed in seeds for arm in ARMS}
        if len(reference) != 1:
            raise ValueError(f"Inconsistent reference for {task}")
        catalogue = reference.pop()
        cells = [f"{limit:.3f}" for limit in bounds[task]]
        cells.append(f"{catalogue/100:.2f}")
        for arm in ARMS:
            fractions = [groups[arm][s, task]["best_fraction"] for s in seeds]
            values = [area_pixels(f) for f in fractions if f]
            if values:
                best = min(values)
                amount = f"{best/100:.2f}"
                if best < catalogue:
                    amount = r"\textbf{" + amount + "}"
                cells.extend([str(len(values)), amount])
            else:
                cells.extend(["0", r"\textemdash"])
        by_task.append(" & ".join(cells) + r"\\")
    for name, lines in [("benchmark_summary_m4", overview), ("benchmark_tasks_m4", by_task)]:
        lines[-1] = lines[-1].removesuffix(r"\\").rstrip()
        (ROOT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build_tables()
