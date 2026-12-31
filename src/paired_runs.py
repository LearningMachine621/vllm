"""Repeated measures on the same questions. Sample questions, never duplicate runs."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from e2e_compare import quality_rows

SEED = 20261230
NRESAMPLE = 10000


def interval(values, block=1):
    """Paired interval. Index 0 is always question/window identity."""
    x = np.asarray(values, dtype=float)
    assert len(x) % block == 0
    rng = np.random.default_rng(SEED)
    total = sum(np.roll(x, -i, axis=0) for i in range(block))
    batch = []
    for _ in range(NRESAMPLE // 100):
        ids = rng.integers(0, len(x), size=(100, len(x) // block))
        batch.append(total[ids].sum(axis=1) / len(x))
    return np.quantile(np.concatenate(batch), [0.025, 0.975], axis=0).tolist()


def tasks_delta(x, y, task):
    runs = [x[0][task], x[1][task], y[0][task], y[1][task]]
    assert all(len(r) == len(runs[0]) for r in runs)
    for rows in zip(*runs, strict=True):
        assert len({(a["i"], a["prompt_sha256"], a["input_n"]) for a in rows}) == 1
    vals = np.array(
        [
            [[100 * int(v["correct"]), v["n"], 100 * int(v["at_limit"])] for v in r]
            for r in runs
        ]
    )
    shift = (vals[2:] - vals[:2]).mean(axis=0)
    bounds = np.asarray(interval(shift))
    return {
        "questions": len(shift),
        "score_delta_pp": float(shift[:, 0].mean()),
        "score_ci95_pp": bounds[:, 0].tolist(),
        "output_delta_tokens": float(shift[:, 1].mean()),
        "output_ci95_tokens": bounds[:, 1].tolist(),
        "length_limit_delta_pp": float(shift[:, 2].mean()),
        "correctness_changed_between_runs": [
            int((vals[i, :, 0] != vals[i + 1, :, 0]).sum()) for i in (0, 2)
        ],
    }


def compare(arms, left, right):
    l = [arms[left], arms[left + "2"]]
    r = [arms[right], arms[right + "2"]]
    series = [quality_rows(t["ranks"]) for t in l + r]
    for recs in zip(*series, strict=True):
        assert len({(x["i"], x["sha256"], x["tokens"]) for x in recs}) == 1
        assert recs[0]["tokens"] == 1024
    vals = np.asarray([[s["loss"] / 1024 for s in recs] for recs in series])
    diffs = (vals[2:] - vals[:2]).mean(axis=0)
    out = {
        "nll_delta": float(diffs.mean()),
        "nll_ci95": interval(diffs, 4),
        "delta_ppl_pct": math.expm1(float(diffs.mean())) * 100,
    }
    for task in ("gsm", "math"):
        out[task] = tasks_delta(l, r, task)
    return out


def aggregate(root, public):
    arms = {}
    for k in ("pnative", "pold", "pnew", "pwo"):
        for suff in ("", "2"):
            tag = k + suff
            arms[tag] = {
                "ranks": [
                    json.loads((root / tag / f"rank{j}.json").read_text())
                    for j in range(8)
                ]
            }
            for task in ("gsm", "math"):
                path = root / tag / (task + ".json")
                if not path.exists():
                    path = public.parent / f"{tag}_{task}_scores.json"
                arms[tag][task] = json.loads(path.read_text())
    details = json.loads(public.read_text())
    results = {}
    for x, y in (
        ("pnative", "pwo"),
        ("pnative", "pnew"),
        ("pnative", "pold"),
        ("pold", "pnew"),
    ):
        a = compare(arms, x, y)
        change = {}
        for batch in ("1", "31", "32", "96"):
            deltas = []
            for suffix in ("", "2"):
                b = details["arms"][x + suffix]["throughput"][batch][
                    "output_tokens_per_sec"
                ]
                c = details["arms"][y + suffix]["throughput"][batch][
                    "output_tokens_per_sec"
                ]
                deltas.append((c / b - 1) * 100)
            change[batch] = deltas
        a["throughput_delta_pct"] = change
        results[y + "_minus_" + x] = a
    return {"seed": SEED, "resamples": NRESAMPLE, "pairs": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("gpu/results"))
    p.add_argument("--public", type=Path, default=Path("evidence/public.json"))
    args = p.parse_args()
    print(json.dumps(aggregate(args.root, args.public), indent=2, allow_nan=False))
