"""Notebook controls for matched trajectories and the recorded reconstruction."""
import base64
import gzip
import json
from html import escape
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TEMPLATE = (HERE / "comparison_player.html").read_text()


def native_bits(mask):
    return base64.b64encode(np.packbits(mask).tobytes()).decode()


def cases(inputs):
    path = inputs / "visualization/comparisons"
    return json.loads((path / "index.json").read_text())


def comparison(inputs, key):
    with gzip.open(inputs / "visualization/comparisons" / key, "rt") as handle:
        return json.load(handle)


def reconstruction(inputs):
    path = inputs / "visualization/data/nov30_intro_reconstruction.npz"
    with np.load(path, allow_pickle=False) as data:
        accepted = data["accepted"].astype(bool)
        target = data["target"].astype(bool)
        if not bool(data["accepted_pass"]):
            raise ValueError("The reconstruction evidence did not pass the recorded acceptance criteria.")
        frames = []
        for index, current in enumerate(accepted):
            union = np.count_nonzero(~target | ~current)
            iou = np.count_nonzero(~target & ~current) / union
            frames.append([index, native_bits(current), 100 * current.mean(), [iou], None])
        reference = [0, native_bits(target), 100 * target.mean(), [1.0], None]
        return {"task": "S100-007 · Recorded pore reconstruction", "resolution": target.shape[0],
                "tracks": {"Accepted reconstruction": {"frames": frames, "stop": "recorded acceptance"}},
                "reference": {"name": "Target pore geometry", "frame": reference}}


def frame_html(record):
    payload = json.dumps(record, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    page = TEMPLATE.replace("__PAYLOAD__", payload)
    return f'<iframe title="Lattice comparison" style="width:100%;height:555px;border:0" srcdoc="{escape(page, quote=True)}"></iframe>'


def matched_summary(inputs):
    import pandas as pd

    rows = []
    for key in cases(inputs):
        record = comparison(inputs, key)
        reference = record["reference"]["frame"][2]
        for name, track in record["tracks"].items():
            frames = track["frames"]
            best = min((row[2] for row in frames if row[4]), default=None)
            rows.append({
                "demand": record["task"], "start": record["seed"], "method": name,
                "ever_feasible": best is not None, "terminal_feasible": frames[-1][4],
                "lighter_than_metaset": best is not None and round(best * 100) < round(reference * 100),
                "best_solid_percent": best, "reference_solid_percent": reference,
            })
    results = pd.DataFrame(rows)
    summary = results.groupby("method", sort=False).agg(
        pairs=("start", "size"), ever_feasible=("ever_feasible", "sum"),
        terminal_feasible=("terminal_feasible", "sum"),
        lighter_than_metaset=("lighter_than_metaset", "sum"))
    return results, summary


def display_player(inputs):
    from IPython.display import HTML, display
    import ipywidgets as widgets

    index = cases(inputs)
    featured_tasks = {"R068": "Successful lightweight design", "R035": "Failure to save material"}
    other_tasks = sorted({key.split("_")[0] for key in index} - featured_tasks.keys())
    tasks = [(f"{key} · {label}", key) for key, label in featured_tasks.items()]
    tasks.extend((key, key) for key in other_tasks)
    random_files = sorted((inputs / "visualization/comparisons").glob("random_*.json.gz"))
    random_options = [(f"Exploratory random walk · {item.name.split('_')[1].split('.')[0]}",
                       item.name) for item in random_files]
    mode = widgets.Dropdown(options=[("Matched stiffness benchmark", "matched"),
                                     ("Recorded pore reconstruction", "reconstruction"), *random_options],
                            description="Study", layout=widgets.Layout(width="305px"))
    task = widgets.Dropdown(options=tasks, value="R068", description="Demand")
    seed = widgets.Dropdown(description="Start")
    output = widgets.Output()

    def draw(*_):
        task.disabled = seed.disabled = mode.value != "matched"
        if mode.value == "matched" and seed.value is None:
            return
        with output:
            output.clear_output(wait=True)
            if mode.value == "matched":
                record = comparison(inputs, f"{task.value}_{seed.value}.json.gz")
            elif mode.value == "reconstruction":
                record = reconstruction(inputs)
            else:
                record = comparison(inputs, mode.value)
            display(HTML(frame_html(record)))

    def update_starts(*_):
        options = [key.removesuffix(".json.gz").split("_")[1] for key in index
                   if key.startswith(f"{task.value}_")]
        featured = {"R035": "261128100", "R068": "261128105"}.get(task.value)
        seed.options = options
        seed.value = featured if featured in options else options[0]
        draw()

    update_starts()
    task.observe(update_starts, names="value")
    seed.observe(draw, names="value")
    mode.observe(draw, names="value")
    display(widgets.VBox([widgets.HBox([mode, task, seed],
                                      layout=widgets.Layout(flex_flow="row wrap")), output]))
