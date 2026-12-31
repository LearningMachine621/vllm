"""Re-aggregate DP8 per-rank data, checking input identity for each contrast."""

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path

import numpy as np

from gsm_compare import paired, summary
from native_control import compare_quality
from questions import grade_math, math_data

WORLD = 8


def read(path):
    return json.loads(path.read_bytes())


def load_run(root, tag):
    folder = root / tag
    ranks = [read(folder / f"rank{r}.json") for r in range(WORLD)]
    for i, row in enumerate(ranks):
        assert row["rank"] == i and row["tag"] == tag
        for k in (
            "variant",
            "scope",
            "tasks",
            "settings",
            "python",
            "torch",
            "device",
            "eligible_python",
            "kernel_check",
        ):
            if row[k] != ranks[0][k]:
                raise ValueError(f"Rank {i} mismatch in {k} for {tag}")
    assert len({a["i"] for r in ranks for a in r["quality"]}) == 256
    return ranks


def examples(root, tag, task):
    items = []
    gold = math_data() if task == "math" else None
    for rank in range(WORLD):
        part = read(root / tag / f"{task}{rank}.json")
        for row in part:
            assert row["i"] % WORLD == rank and row["n"] >= 1
            if task == "math":
                raw = row.pop("box")
                row["parsed"] = bool(raw)
                row["correct"] = grade_math(gold[row["i"]][1], raw)
            assert isinstance(row["correct"], bool)
            items.append(row)
    items.sort(key=lambda row: row["i"])
    assert [r["i"] for r in items] == list(range(1319 if task == "gsm" else 500))
    return items


def aligned(root, tag, ranks):
    ids, lp, preds = [], [], []
    for r, rank in enumerate(ranks):
        with np.load(root / tag / f"aligned{r}.npz", allow_pickle=False) as d:
            assert d["i"].tolist() == [x["i"] for x in rank["quality"]]
            np.testing.assert_allclose(
                -d["logp"].astype(float).sum(axis=1),
                [x["loss"] for x in rank["quality"]],
                atol=1e-4,
                rtol=1e-7,
            )
            ids.extend(d["i"].tolist())
            lp.append(d["logp"])
            preds.append(d["top5"])
    assert sorted(ids) == list(range(256))
    order = np.argsort(ids)
    lp, top = np.concatenate(lp)[order], np.concatenate(preds)[order]
    assert lp.shape == (256, 1024) and top.shape == (256, 1024, 5)
    assert np.isfinite(lp).all() and np.all(np.diff(np.sort(top, axis=-1), axis=-1) > 0)
    return lp, top


def drift(a, b):
    orig, left = a
    new, right = b
    assert orig.shape == new.shape and left.shape == right.shape
    errors = np.abs(orig.astype(float) - new)
    others = (left[..., None] == right[..., None, :]).any(axis=-1)
    return {
        "mean_abs_logprob": float(errors.mean()),
        "p95_abs_logprob": float(np.quantile(errors, 0.95)),
        "p99_abs_logprob": float(np.quantile(errors, 0.99)),
        "max_abs_logprob": float(errors.max()),
        "top1_flip_pct": float((left[..., 0] != right[..., 0]).mean() * 100),
        "top5_overlap_pct": float(others.mean() * 100),
    }


def perf(ranks):
    out = {}
    for batch in ranks[0]["throughput"]:
        series = [r["throughput"][batch]["runs"] for r in ranks]
        assert len(series) == 8 and all(len(t) == 7 for t in series)
        elapsed = [
            max(s["seconds"] for s in parts) for parts in zip(*series, strict=True)
        ]
        assert min(elapsed) > 0
        out[batch] = {
            "seconds": elapsed,
            "output_tokens_per_sec": int(batch) * 64 * 8 / statistics.median(elapsed),
            "cv_pct": 100 * statistics.stdev(elapsed) / statistics.mean(elapsed),
        }
    return out


def arm_summary(ranks, tasks):
    labels = [v for row in ranks for v in row["quality"]]
    denom = sum(r["tokens"] for r in labels)
    assert denom == 262144
    nll = math.fsum(r["loss"] for r in labels) / denom
    out = {
        k: ranks[0][k]
        for k in (
            "variant",
            "scope",
            "device",
            "torch",
            "python",
            "eligible_python",
            "settings",
        )
    }
    out.update(
        nll=nll,
        ppl=math.exp(nll),
        top1_pct=100 * sum(r["hits"] for r in labels) / denom,
        init_s=max(v["init_sec"] for v in ranks),
        init_peak_mib=max(v["peak_init_mib"] for v in ranks),
        peak_mib=max(v["peak_run_mib"] for v in ranks),
        online=ranks[0]["kernel_check"]["online"],
        kernels=ranks[0]["kernel_check"]["kernels"],
    )
    if "throughput" in ranks[0]:
        out["throughput"] = perf(ranks)
    for task, data in tasks.items():
        sizes = [x["n"] for x in data]
        out[task] = {
            **summary(data),
            "length_mean": statistics.mean(sizes),
            "length_median": statistics.median(sizes),
            "length_p95": float(np.quantile(sizes, 0.95)),
        }
    return out


def generation_delta(a, b):
    stats = paired(a, b)
    deltas = np.array([v["n"] - u["n"] for u, v in zip(a, b, strict=True)])
    finished = [
        v["n"] - u["n"]
        for u, v in zip(a, b, strict=True)
        if not u["at_limit"] and not v["at_limit"]
    ]
    stats.update(
        length_delta_mean=float(deltas.mean()),
        length_delta_median=float(np.median(deltas)),
        compared_finished=len(finished),
        shorter_finished=sum(x < 0 for x in finished),
        longer_finished=sum(x > 0 for x in finished),
        tied_finished=sum(x == 0 for x in finished),
    )
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("gpu/results"))
    p.add_argument("--output", type=Path, default=Path("evidence/public.json"))
    p.add_argument(
        "--tags",
        nargs="+",
        default=[
            "pnative",
            "pold",
            "pnew",
            "pwo",
            "pquery",
            "poutput",
            "pnative2",
            "pold2",
            "pnew2",
            "pwo2",
        ],
    )
    args = p.parse_args()
    ranks, arrays, jobs = {}, {}, {}
    out = {"arms": {}, "contrasts": {}}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for tag in args.tags:
        data = load_run(args.root, tag)
        ranks[tag] = data
        jobs[tag] = {
            t: examples(args.root, tag, t)
            for t in ("gsm", "math")
            if t in data[0]["tasks"]
        }
        arrays[tag] = aligned(args.root, tag, data)
        out["arms"][tag] = arm_summary(data, jobs[tag])
        for task, rows in jobs[tag].items():
            path = args.output.parent / f"{tag}_{task}_scores.json"
            path.write_text(json.dumps(rows, allow_nan=False) + "\n")
    for x, y in itertools.combinations(args.tags, 2):
        left, right = ranks[x], ranks[y]
        for k in ("python", "torch", "device", "settings"):
            if left[0][k] != right[0][k]:
                raise ValueError(f"Different {k} in {x}/{y}")
        c = compare_quality(left, right)
        c.update(drift(arrays[x], arrays[y]))
        if "throughput" in left[0] and "throughput" in right[0]:
            c["throughput_change_pct"] = {}
            for batch, res in out["arms"][x]["throughput"].items():
                for u, v in zip(left, right, strict=True):
                    assert (
                        u["throughput"][batch]["prompt_sha256"]
                        == v["throughput"][batch]["prompt_sha256"]
                    )
                ratio = (
                    out["arms"][y]["throughput"][batch]["output_tokens_per_sec"]
                    / res["output_tokens_per_sec"]
                )
                c["throughput_change_pct"][batch] = 100 * (ratio - 1)
        for t in sorted(jobs[x].keys() & jobs[y].keys()):
            c[t] = generation_delta(jobs[x][t], jobs[y][t])
        out["contrasts"][y + "_minus_" + x] = c
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for k, a in out["arms"].items():
        print(k, a["nll"], {t: a[t]["correct"] for t in ("gsm", "math") if t in a})
    print("verified", len(ranks), "arms", len(out["contrasts"]), "pairs")


if __name__ == "__main__":
    main()
