"""Audit independent raw layer data, including the two BF16 guards."""

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def check_weights(root):
    d = read(root / "weights.json")
    assert sorted(map(int, d)) == list(range(40))
    cases = []
    for rows in d.values():
        assert list(map(int, rows)) == [
            31,
            32,
            35,
            96,
            128,
            129,
            256,
            512,
            1025,
            1344,
            2048,
            2049,
        ]
        for m, row in rows.items():
            m = int(m)
            assert row["output_values"] == m * 5120
            assert row["fused"] == (32 <= m <= 2048)
            if row["fused"]:
                assert row["codes"] == m * 8192 and row["scales"] == m * 64
            if m in (35, 129):
                assert row["replay_equal"]
            cases.append(row)
    totals = {
        k: sum(r.get(k, 0) for r in cases)
        for k in (
            "output_diff",
            "code_diff",
            "scale_diff",
            "codes",
            "scales",
            "output_values",
            "fused",
            "replay_equal",
        )
    }
    totals.update(layers=len(d), cases=len(cases))
    for k in ("output_diff", "code_diff", "scale_diff"):
        assert totals[k] == 0
    return totals


def aggregate(root, name):
    run = read(root / (name + ".json"))
    assert run["rounds"] == 60 and run["python"] == "3.14.10"
    assert sorted(map(int, run["layers"])) == [0, 19, 39]
    series = list(run["layers"].values())
    assert all(
        row["kernel"]
        == (
            "DeepGemmFp8BlockLinearKernel"
            if name == "direct"
            else "FlashInferFp8DeepGemmDynamicBlockLinearKernel"
        )
        for row in series
    )
    stats = {}
    for cases in zip(*(layer["measurements"] for layer in series), strict=True):
        m = cases[0]["rows"]
        assert all(
            case["rows"] == m and case["fused"] == (32 <= m <= 2048) for case in cases
        )
        changes = []
        medians = []
        for r in cases:
            assert r["output_diff"] == r["code_diff"] == r["scale_diff"] == 0
            assert len(r["us"]) == 2 and all(len(v) == 120 for v in r["us"])
            a, b = map(statistics.median, r["us"])
            assert [a, b] == r["median_us"] and min(a, b) > 0
            assert math.isclose(r["change_pct"], 100 * (b / a - 1), abs_tol=1e-9)
            changes.append(100 * (1 - b / a))
            medians.append([a, b])
        stats[str(m)] = {
            "fused": cases[0]["fused"],
            "median_us": np.median(medians, axis=0).tolist(),
            "median_reduction_pct": statistics.median(changes),
            "range_pct": [min(changes), max(changes)],
            "per_layer_pct": changes,
        }
    assert len(stats) == 23
    return stats


def summary(root):
    return {
        "validity": check_weights(root),
        "direct": aggregate(root, "direct"),
        "auto": aggregate(root, "auto"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("gpu/fast/results"))
    p.add_argument("--weights-only", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            (check_weights if a.weights_only else summary)(a.root),
            indent=2,
            allow_nan=False,
        )
    )
