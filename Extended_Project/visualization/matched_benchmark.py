"""Compare FEM-verified incumbents for the same ten roots and 24 demands."""
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from m4_figures.draw import plt, style

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BASELINES = ("SIMP", "M1", "M2", "M3", "M4-64x2", "M4-64x3")
POLICIES = (*BASELINES, "Teacher", "MedianGNN", "CNN")
DETAIL = ("SIMP", "Teacher", "M4-64x3", "MedianGNN", "CNN")
NAMES = dict(SIMP="SIMP", M1="历史 GNN（M1）", M2="示范 GNN（M2）", M3="反馈 GNN（M3）",
             Teacher="八候选实算教师", MedianGNN="M4 两层 GNN（训练种子 6912）", CNN="全量周期 CNN")
NAMES.update({"M4-64x2": "M4 两层 GNN（训练种子 6910）", "M4-64x3": "M4 三层 GNN（训练种子 6910）"})
NAMES_EN = dict(SIMP="SIMP", M1="Historical GNN (M1)", M2="Demonstration GNN (M2)",
                M3="Feedback GNN (M3)", Teacher="Eight-candidate teacher",
                MedianGNN="M4 two-layer GNN (training seed 6912)", CNN="Full-data periodic CNN")
NAMES_EN.update({"M4-64x2": "M4 two-layer GNN (training seed 6910)",
                 "M4-64x3": "M4 three-layer GNN (training seed 6910)"})


def rows(name):
    with (DATA / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def pixels(s):
    return round(float(s) * 10000) if s != "" else None


def truth(s):
    return {"True": True, "1": True, "False": False, "0": False}[s]


@dataclass(frozen=True)
class Result:
    best: int | None
    end: bool
    first: int | None


def observation(r):
    return Result(pixels(r["best_fraction"]), truth(r["terminal_feasible"]),
                  int(r["first_feasible"]) if r["first_feasible"] else None)


def insert(group, key, value):
    if key in group:
        raise ValueError(f"Duplicate trajectory {key}")
    if (value.first is None) != (value.best is None) or (value.end and value.best is None):
        raise ValueError(f"Inconsistent feasibility at {key}")
    group[key] = value


def read_panel():
    data = defaultdict(dict)
    library = {}
    for r in rows("benchmark_m4_240.csv"):
        key = r["seed"], r["task"]
        ref = pixels(r["metaset_fraction"])
        if ref is None or library.setdefault(key[1], ref) != ref:
            raise ValueError("Different library reference for the same demand")
        insert(data[r["arm"]], key, observation(r))

    fits = sorted((r for r in rows("scaling_study.csv") if r["fraction_sixteenths"] == "16"),
                  key=lambda r: int(r["dev_feasible_hits"]))
    if len(fits) != 3:
        raise ValueError("Three independent training seeds define the median GNN")
    seed = fits[1]["seed"]
    for r in rows("scaling_cases.csv"):
        if (r["experiment"], r["fraction_sixteenths"], r["seed"]) == ("volume", "16", seed):
            key = r["root_seed"], r["task"]
            best = int(r["best_solid_pixels"]) if r["best_solid_pixels"] else None
            insert(data["MedianGNN"], key, Result(best, truth(r["terminal_feasible"]),
                   int(r["first_feasible"]) if r["first_feasible"] else None))
    for policy, filename in (("Teacher", "nov30_teacher_cases.csv"), ("CNN", "nov30_model_cnn_full_cases.csv")):
        for r in rows(filename):
            key = r["seed"], r["task"]
            if r.get("metaset_fraction") and pixels(r["metaset_fraction"]) != library[key[1]]:
                raise ValueError(f"Different library references for {key}")
            insert(data[policy], key, observation(r))

    req = {r["task"]: tuple(float(r[k]) for k in ("Ex_min", "Ey_min", "Gxy_min"))
           for r in rows("benchmark_requirements.csv")}
    keys = {(str(seed), task) for seed in range(261128100, 261128110) for task in req}
    if len(keys) != 240 or any(set(data[policy]) != keys for policy in POLICIES):
        raise ValueError("All arms must cover the same frozen 24 x 10 panel")
    return data, library, req


def write_tables(data, library, req, languages=("zh", "en")):
    overall = {"zh": [], "en": []}
    for policy in POLICIES:
        r = data[policy]
        solved = [key for key, v in r.items() if v.best is not None]
        wins = sum(r[key].best < library[key[1]] for key in solved)
        pair = [key for key in solved if data["SIMP"][key].best is not None]
        beat_simp = sum(r[key].best < data["SIMP"][key].best for key in pair)
        last = f"{beat_simp}/{len(pair)}" if policy != "SIMP" else r"\textemdash"
        end = sum(v.end for v in r.values())
        for language, names in (("zh", NAMES), ("en", NAMES_EN)):
            overall[language].append(
                f"{names[policy]} & {len(solved)} & {wins} & {end} & {last}" + r"\\"
            )
    detail = []
    for task in sorted(req, key=req.get):
        ref = library[task]
        cells = [task, *[f"{x:.3f}" for x in req[task]], f"{ref/100:.2f}"]
        for policy in DETAIL:
            values = [r.best for (_, t), r in data[policy].items() if t == task and r.best is not None]
            cells.append(str(len(values)))
            if values:
                val = f"{min(values)/100:.2f}"
                cells.append(r"\textbf{" + val + "}" if min(values) < ref else val)
            else:
                cells.append(r"\textemdash")
        detail.append(" & ".join(cells) + r"\\")
    outputs = []
    if "zh" in languages:
        outputs.extend((("matched_overview_zh", overall["zh"]),
                        ("matched_tasks_zh", detail.copy())))
    if "en" in languages:
        outputs.extend((("matched_overview_en", overall["en"]),
                        ("matched_tasks_en", detail.copy())))
    for name, lines in outputs:
        lines[-1] = lines[-1].removesuffix(r"\\")
        (ROOT / f"{name}.tex").write_text("\n".join(lines) + "\n")



def paired_material(left, right):
    common = [k for k in left if left[k].best is not None and right[k].best is not None]
    lighter = sum(left[k].best < right[k].best for k in common)
    equal = sum(left[k].best == right[k].best for k in common)
    return len(common), lighter, len(common) - lighter - equal, equal


def encoder_pairs(data, library):
    quarter = {"cnn_f04_s6910": {}, "gnn64x2_f04_s6910": {}}
    for r in rows("nov30_model_eval_cases.csv"):
        if r["model"] in quarter:
            insert(quarter[r["model"]], (r["seed"], r["task"]), observation(r))
    comparisons = (
        ("四分之一", "6910（中位）", quarter["cnn_f04_s6910"], quarter["gnn64x2_f04_s6910"]),
        ("全量", "6910", data["CNN"], data["M4-64x2"]),
        ("全量", "6912（中位）", data["CNN"], data["MedianGNN"]),
    )
    lines = []
    for label, seed, cnn, gnn in comparisons:
        if set(cnn) != set(data["SIMP"]) or set(gnn) != set(cnn):
            raise ValueError("Encoder comparison requires 240 matched tasks")
        common, cw, gw, ties = paired_material(cnn, gnn)
        solved = [k for k in cnn if cnn[k].best is not None and gnn[k].best is not None]
        excess = [100 * np.mean([arm[k].best / library[k[1]] - 1 for k in solved])
                  for arm in (cnn, gnn)]
        lines.append(f"{label} & {seed} & {common} & {cw} & {gw} & {ties} & "
                     + f"{excess[0]:.2f} & {excess[1]:.2f}" + r"\\")
    lines[-1] = lines[-1].removesuffix(r"\\")
    (ROOT / "encoder_pairs_rows_zh.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    english = [line.replace("四分之一", "Quarter").replace("全量", "Full")
               .replace("（中位）", " (median)") for line in lines]
    (ROOT / "encoder_pairs_rows_en.tex").write_text("\n".join(english) + "\n", encoding="utf-8")


def teacher_comparison(data, languages=("zh", "en")):
    teacher = data["Teacher"]
    counts_zh = []
    counts_en = []
    labels = (
        ("CNN", "全量 CNN", "full-data CNN"),
        ("MedianGNN", "全量两层 GNN（训练种子 6912）", "full-data two-layer GNN (training seed 6912)"),
    )
    for method, label_zh, label_en in labels:
        common, teacher_wins, model_wins, ties = paired_material(teacher, data[method])
        counts_zh.append(
            f"教师与{label_zh}共同达标的 {common} 例中，"
            f"教师更轻 {teacher_wins} 次，网络更轻 {model_wins} 次，持平 {ties} 次。"
        )
        tie_text = "no tasks tied" if ties == 0 else f"{ties} tasks tied"
        counts_en.append(
            f"Among the {common} tasks feasible for both the teacher and the {label_en}, "
            f"the teacher used less solid on {teacher_wins}, the network on {model_wins}, "
            f"and {tie_text}."
        )
    if "zh" in languages:
        (ROOT / "matched_teacher_pairs_zh.tex").write_text("".join(counts_zh) + "\n", encoding="utf-8")
    if "en" in languages:
        (ROOT / "matched_teacher_pairs_en.tex").write_text(" ".join(counts_en) + "\n", encoding="utf-8")


def write_headline(data, library):
    counts = {}
    for key in ("Teacher", "CNN", "MedianGNN", "SIMP"):
        arm = data[key]
        feasible = [case for case, row in arm.items() if row.best is not None]
        wins = sum(arm[case].best < library[case[1]] for case in feasible)
        counts[key] = len(feasible), wins
    outcome = (
        "在 240 个同题任务中，八候选实算教师、全量 CNN、按开发集取中位的全量两层 GNN 和 SIMP "
        f"分别在 {counts['Teacher'][0]}、{counts['CNN'][0]}、{counts['MedianGNN'][0]}、{counts['SIMP'][0]} "
        f"例中找到合格结构，其中严格轻于同题最轻合格库单胞的分别为 {counts['Teacher'][1]}、"
        f"{counts['CNN'][1]}、{counts['MedianGNN'][1]}、{counts['SIMP'][1]} 例。"
    )
    (ROOT / "matched_headline_zh.tex").write_text(outcome + "\n", encoding="utf-8")


def draw(data, library, zh=True):
    style(zh)
    seeds = sorted({s for s, _ in data["SIMP"]})
    cmap = LinearSegmentedColormap.from_list("counts", ["#f5faff", "#91bce4", "#123d70"])
    names = ("SIMP", "教师", "三层图网", "两层图网", "卷积网") if zh else ("SIMP", "Teacher", "GNN-3", "GNN-2", "CNN")
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.85), layout="constrained")
    for ax, mode in zip(axes, ("feasible", "lighter")):
        mat = np.zeros((len(seeds), len(DETAIL)), dtype=int)
        for j, policy in enumerate(DETAIL):
            for (seed, task), r in data[policy].items():
                if r.best is not None and (mode == "feasible" or r.best < library[task]):
                    mat[seeds.index(seed), j] += 1
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=24, aspect="auto", interpolation="nearest")
        for (i,j), v in np.ndenumerate(mat):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > 16 else "#152538", fontsize=8)
        ax.set_xticks(range(len(names)), names)
        ax.set_yticks(range(len(seeds)), list("ABCDEFGHIJ"))
        ax.set_ylabel("共同起点" if zh else "Starting cell")
        ax.set_title(("沿途找到合格单胞" if zh else "Ever feasible") if mode == "feasible" else ("沿途合格且比库参照轻" if zh else "Lighter than library reference"))
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(ROOT/f"figures/matched_methods_{'zh' if zh else 'en'}.pdf", bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


if __name__ == "__main__":
    data, refs, requirements = read_panel()
    write_tables(data, refs, requirements)
    teacher_comparison(data)
    encoder_pairs(data, refs)
    write_headline(data, refs)
    draw(data, refs)
    draw(data, refs, False)
