"""Repeated paired GSM8K and real activation comparisons for the HTTP benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np

from paired_runs import interval


def read(path):
    return json.loads(path.read_bytes())


def compute(root):
    items = []
    references = None
    for arm in ("httpbase", "httpport"):
        rows = []
        for i in range(3):
            records = read(root / arm / f"gsm{i}.json")
            assert [row["i"] for row in records] == list(range(1319))
            loc = [(row["prompt_sha256"], row["input_n"]) for row in records]
            if references is None:
                references = loc
            assert references == loc
            assert all(type(x["correct"]) == bool for x in records)
            rows.append([int(x["correct"]) for x in records])
        items.append(rows)
    a, b = np.asarray(items, dtype=float)
    shift = (b - a).mean(0) * 100
    estimates = {
        "reference": a.sum(axis=1).astype(int).tolist(),
        "candidate": b.sum(axis=1).astype(int).tolist(),
        "reference_accuracy_pct": float(a.mean() * 100),
        "candidate_accuracy_pct": float(b.mean() * 100),
        "delta_pp": float(shift.mean()),
        "ci95_pp": interval(shift),
        "mixed_correctness_count": [
            int((t.max(axis=0) != t.min(axis=0)).sum()) for t in (a, b)
        ],
    }
    layers = []
    for rank in range(8):
        row = read(root / "httpport" / f"handoff{rank}.json")
        assert row["rank"] == rank
        assert len(row["layers"]) == 40
        for layer in row["layers"].values():
            assert (
                layer["elements"] == layer["m"] * 8192
                and layer["scales"] == layer["m"] * 64
            )
            layers.append(layer)
    return {
        "replications": estimates,
        "probes": len(layers),
        "actual_rows": sorted({s["m"] for s in layers}),
        "totals": {
            k: sum(v[k] for v in layers)
            for k in ("elements", "scales", "code_diff", "scale_diff")
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    print(json.dumps(compute(p.parse_args().root), indent=2))
