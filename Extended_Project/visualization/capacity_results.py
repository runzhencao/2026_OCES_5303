"""Build the paired GNN capacity table from the completed trajectory-level records."""
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHITECTURES = ("32x2", "64x2", "96x2", "64x1", "64x3", "64x4", "76x1", "56x3", "52x4")


def main():
    groups = defaultdict(dict)
    with (ROOT / "data/gnn_capacity_cases.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = row["初态"], row["题号"]
            name = row["模型"]
            if key in groups[name]:
                raise ValueError((name, key))
            groups[name][key] = row
    # The original full-data 64-by-3 benchmark predates the capacity sweep.
    with (ROOT / "data/benchmark_m4_240.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["arm"] == "M4-64x3":
                key = row["seed"], row["task"]
                groups["gnn64x3_f16_s6910"][key] = {
                    "最佳达标面积率": row["best_fraction"],
                    "METASET面积率": row["metaset_fraction"],
                }
    cells = {}
    for fraction in (4, 16):
        members = {name: rows for name, rows in groups.items() if f"_f{fraction:02}_" in name}
        first = next(iter(members.values()))
        if len(first) != 240 or any(rows.keys() != first.keys() for rows in members.values()):
            raise ValueError("Incomplete paired panel")
        common = [case for case in first if all(rows[case]["最佳达标面积率"] for rows in members.values())]
        for name, rows in members.items():
            feasible = [r for r in rows.values() if r["最佳达标面积率"]]
            wins = sum(round(10000*float(r["最佳达标面积率"])) < round(10000*float(r["METASET面积率"])) for r in feasible)
            excess = sum(100*(round(10000*float(rows[case]["最佳达标面积率"])) /
                              round(10000*float(rows[case]["METASET面积率"]))-1) for case in common)/len(common)
            cells[name] = [str(len(feasible)), str(wins), f"{excess:.2f}"]
        print(f"{fraction}/16: {len(members)} configurations, {len(common)} shared feasible cases")
    lines = []
    for arch in ARCHITECTURES:
        dims = arch.replace("x", r"\times")
        row = [f"${dims}$"]
        for fraction in (4, 16):
            row += cells.get(f"gnn{arch}_f{fraction:02}_s6910", [r"\multicolumn{3}{c}{\textemdash}"])
        lines.append(" & ".join(row) + r"\\")
    lines[-1] = lines[-1].removesuffix(r"\\")
    (ROOT / "capacity_rows_zh.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
