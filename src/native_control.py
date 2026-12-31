"""Compare fixed-input windows to a separately measured native control."""

import math

import numpy as np
from e2e_compare import quality_rows

SEED = 20261229


DRAWS = 10000


def compare_quality(left, right, *, targets=None, block=4):
    # Do not relax the original throughput/configuration checks. Only a declared
    # change of scope may differ for this separate teacher-forced comparison.
    a, b = (dict(r[0]["settings"]) for r in (left, right))
    if targets is not None and (a.pop("targets"), b.pop("targets")) != targets:
        raise ValueError("Unexpected target contrast")
    if a != b or left[0]["torch"] != right[0]["torch"]:
        raise ValueError("Unpaired model, corpus, software or runtime settings")
    x, y = quality_rows(left), quality_rows(right)
    for u, v in zip(x, y, strict=True):
        if (u["i"], u["sha256"], u["tokens"]) != (v["i"], v["sha256"], v["tokens"]):
            raise ValueError("Input identity or token count changed")
    data = np.array(
        [
            (v["loss"] - u["loss"], 100 * (v["hits"] - u["hits"]), u["tokens"])
            for u, v in zip(x, y, strict=True)
        ]
    )
    n = len(data)
    if n % block or not np.isfinite(data).all():
        raise ValueError("Invalid windows")
    rng = np.random.default_rng(SEED)
    start = rng.integers(0, n, size=(DRAWS, n // block))
    circular = sum(np.roll(data, -offset, axis=0) for offset in range(block))
    samples = circular[start].sum(axis=1)
    limits = np.quantile(samples[:, :2] / samples[:, 2:], [0.025, 0.975], axis=0)
    nll, top1 = data[:, :2].sum(axis=0) / data[:, 2].sum()
    return {
        "positions": int(data[:, 2].sum()),
        "windows": n,
        "delta_nll": float(nll),
        "nll_ci95": limits[:, 0].tolist(),
        "delta_ppl_pct": 100 * math.expm1(nll),
        "ppl_pct_ci95": [100 * math.expm1(z) for z in limits[:, 0]],
        "delta_top1_pp": float(top1),
        "top1_pp_ci95": limits[:, 1].tolist(),
        "higher_nll_windows": int((data[:, 0] > 0).sum()),
        "lower_nll_windows": int((data[:, 0] < 0).sum()),
    }
