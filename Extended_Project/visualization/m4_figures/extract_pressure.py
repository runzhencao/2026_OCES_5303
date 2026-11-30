"""Read the recorded first pressure edit and its two matching masks; emit NPZ to stdout.

Run in periodic_dataset_20261123 on the Studio with the CALMIDE environment.
"""
import json
import sys
from pathlib import Path

import numpy as np


TRAJECTORY = Path("cases/v16_random_menu_24000/04_run/attempts/m4_pair24_r02/261128100/R035/m4_d2/summary.json")
CONFIG = Path("inputs/packed_reference.json")


def observed_mask(record):
    path = Path(record["physics"]["fem"])
    mechanics = json.loads(path.read_text())
    with np.load(path.with_name(mechanics["fields"]), allow_pickle=False) as archive:
        material = archive["native_mask"]
    assert material.shape == (100, 100) and material.dtype == bool
    assert abs(material.mean() - record["physics"]["rho"]) < 1e-6
    return material, str(path.relative_to(Path.cwd()))


def main():
    trajectory = json.loads(TRAJECTORY.read_text())
    assert trajectory["task"] == "R035" and trajectory["arm"] == "m4_d2"
    before, after = trajectory["frames"][:2]
    action = after["action"]
    assert (before["step"], after["step"], action["op"]) == (0, 1, "pressure")
    parameters = json.loads(CONFIG.read_text())["physics"]
    assert parameters["pressure_unit"] == "1"
    assert parameters["pressure_model"] == "scalar_bias_without_compression_feedback"

    source = Path(trajectory["root"])
    with np.load(source, allow_pickle=False) as root:
        ids = root["core_ids"]
        kinds = root["kinds"]
        bias = root["pressure_bias"]
        q = root["q"]
        pressure_after = bias.copy()
        changed = [ids.tolist().index(name) for name in action["cores"]]
        # lifecycle_common.advance first copies pressure_bias, then assigns the recorded
        # values at these identities before advancing with a pressure-hold operator.
        pressure_after[changed] = action["pressures"]
        assert not np.any(root["compression_modulus"]) and len(ids) == q.shape[0]
        assert np.all((q == q.max(axis=0)).sum(axis=0) == 1)
        owner = q.argmax(axis=0).astype(np.uint8)
        parent_mask, parent_fem = observed_mask(before)
        child_mask, child_fem = observed_mask(after)
        assert np.array_equal(parent_mask, root["material"] >= .5)
        assert np.array_equal(parent_mask, (q[kinds == "solid"].sum(axis=0) >= .5))
        np.savez_compressed(
            sys.stdout.buffer, q=q, owner=owner, ids=ids, kinds=kinds, pressure_before=bias,
            pressure_applied=pressure_after, parent_mask=parent_mask, child_mask=child_mask,
            source=str(source.relative_to(Path.cwd())), summary=str(TRAJECTORY), config=str(CONFIG),
            fem_before=parent_fem, fem_after=child_fem, action=json.dumps(action),
            pressure_unit=parameters["pressure_unit"], pressure_model=parameters["pressure_model"])


if __name__ == "__main__":
    main()
