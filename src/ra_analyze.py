"""Verify matched SM90 DP4/DP8 handoff runs and aggregate task and timing deltas."""

import argparse
import hashlib
import itertools
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from analyze import aligned, drift, generation_delta, read
from e2e_compare import quality_rows
from gsm_compare import summary
from native_control import compare_quality
from paired_runs import NRESAMPLE, SEED, interval
from questions import DIGEST, grade_math, math_data

COMMON = (
    "scope",
    "kernel_check",
    "settings",
    "python",
    "torch",
    "device",
    "eligible_python",
)
TASKS = {"gsm": 1319, "math": 500}


def digest(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def load(root, tag):
    folder = root / tag
    head = read(folder / "rank0.json")
    cfg = head["settings"]
    assert cfg["world"] in (4, 8) and cfg["inputs"] == 256
    assert cfg["protocol"] == "sm90-wo-a-b-v1" and cfg["datasets"] == DIGEST
    assert head["variant"] in ("base", "port", "control") and head["scope"] == "output"
    assert "coverage" in head["tasks"]
    chk = head["kernel_check"]
    paths = chk["layers"]
    assert chk["online"] == len(set(paths)) == len(paths) == 80
    assert chk["kernels"] == {"DeepGemmFp8BlockLinearKernel": 80}
    assert all(re.fullmatch(cfg["targets"], p) for p in paths)
    assert {p.split(".layers.")[-1] for p in paths} == {
        f"{i}.attn.wo_{which}" for i in range(40) for which in ("a", "b")
    }
    weights = read(folder / "weights.json")
    assert sorted(weights) == sorted(paths)
    assert all(
        len(t) == 2 and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in t)
        for t in weights.values()
    )
    ranks = []
    for i in range(cfg["world"]):
        rank = read(folder / f"rank{i}.json")
        assert (rank["tag"], rank["rank"]) == (tag, i)
        for key in (*COMMON, "variant", "tasks", "checks"):
            if rank[key] != head[key]:
                raise ValueError(f"{tag} rank {i} mismatch in {key}")
        if "wiki" in head["tasks"]:
            assert [r["i"] for r in rank["quality"]] == list(
                range(i, 256, cfg["world"])
            )
            assert all(
                r["tokens"] == 1024
                and math.isfinite(r["loss"])
                and 0 <= r["hits"] <= 1024
                for r in rank["quality"]
            )
        ranks.append(rank)
    return ranks, weights


def handoffs(folder, ranks):
    h = ranks[0]
    sizes = h["settings"]["probe_sizes"]
    counts = {str(n): Counter() for n in sizes}
    actual = {str(n): Counter() for n in sizes}
    prompts = []
    names = {p for p in h["kernel_check"]["layers"] if p.endswith(".wo_b")}
    lo, hi = h["checks"]["min_m"], h["checks"]["max_m"]
    for r in ranks:
        data = read(folder / f"coverage{r['rank']}.json")
        assert list(data) == list(counts) and digest(data) == r["coverage_sha256"]
        for n, probe in data.items():
            prompts.append(probe["prompt_sha256"])
            assert {row[0] for row in probe["rows"]} == names
            for layer, m, kind in probe["rows"]:
                enabled = h["variant"] == "port" and m >= lo and (not hi or m <= hi)
                assert kind == ("fp8" if enabled else "bf16"), (
                    n,
                    layer,
                    m,
                    kind,
                    enabled,
                )
                counts[n][kind] += 1
                actual[n][f"{m}:{kind}"] += 1
    fp8 = sum(x["fp8"] for x in counts.values())
    assert (fp8 > 0) == (h["variant"] == "port")
    return {
        "probe_input_sha256": digest(prompts),
        "by_prompt_length": counts,
        "by_actual_rows": actual,
        "fp8_calls": fp8,
        "bf16_calls": sum(x["bf16"] for x in counts.values()),
    }


def timed(ranks, key):
    cfg = ranks[0]["settings"]
    prefill = key == "prefill"
    sizes = cfg["extra_prefill" if prefill else "batches"]
    out = {}
    for r in ranks:
        assert list(r[key]) == list(map(str, sizes))
    for n in sizes:
        measurements = [r[key][str(n)] for r in ranks]
        series = [r["runs"] for r in measurements]
        assert all(len(s) == cfg["repeats"] for s in series)
        assert all(
            math.isfinite(rec["seconds"]) and rec["seconds"] > 0
            for s in series
            for rec in s
        )
        seconds = [
            max(r["seconds"] for r in repeat) for repeat in zip(*series, strict=True)
        ]
        median = statistics.median(seconds)
        output = cfg["world"] * (1 if prefill else n * cfg["decode_len"])
        incoming = cfg["world"] * (n if prefill else n * cfg["prompt_len"])
        out[str(n)] = {
            "seconds": seconds,
            "median_seconds": median,
            "cv_pct": 100 * statistics.stdev(seconds) / statistics.mean(seconds),
            "output_tokens_per_sec": output / median,
            "input_tokens_per_sec": incoming / median,
            "prompt_sha256": digest([m["prompt_sha256"] for m in measurements]),
            "ranks_with_stable_outputs": sum(
                len({v["output_sha256"] for v in s}) == 1 for s in series
            ),
        }
    return out


def grades(folder, task, world, archived=False):
    if archived:
        rows = read(folder / (task + ".json"))
    else:
        rows = []
        gold = math_data() if task == "math" else None
        for i in range(world):
            for rec in read(folder / f"{task}{i}.json"):
                assert rec["i"] % world == i
                if task == "math":
                    pred = rec.pop("box")
                    rec.update(
                        parsed=bool(pred), correct=grade_math(gold[rec["i"]][1], pred)
                    )
                rows.append(rec)
        rows.sort(key=lambda r: r["i"])
    assert [r["i"] for r in rows] == list(range(TASKS[task]))
    assert all(
        0 < r["n"] <= (256 if task == "gsm" else 4096)
        and type(r["correct"]) is bool
        and r["input_n"] > 0
        for r in rows
    )
    return rows


def arm(root, tag, ranks, weights, tasks):
    r = ranks[0]
    result = {
        k: r[k]
        for k in (
            "variant",
            "scope",
            "settings",
            "torch",
            "python",
            "device",
            "eligible_python",
            "checks",
            "tasks",
        )
    }
    result.update(
        online=r["kernel_check"]["online"],
        kernels=r["kernel_check"]["kernels"],
        rank0_weight_scale_sha256=digest(weights),
        coverage=handoffs(root / tag, ranks),
        init_s=max(q["init_sec"] for q in ranks),
        init_peak_mib=max(q["peak_init_mib"] for q in ranks),
        peak_mib=max(q["peak_run_mib"] for q in ranks),
    )
    if "wiki" in r["tasks"]:
        labels = quality_rows(ranks)
        total = sum(row["tokens"] for row in labels)
        assert total == 262144
        nll = math.fsum(row["loss"] for row in labels) / total
        result.update(
            nll=nll,
            ppl=math.exp(nll),
            top1_pct=sum(row["hits"] for row in labels) * 100 / total,
        )
    for key in ("throughput", "prefill"):
        if key in r:
            result[key] = timed(ranks, key)
    for task, rows in tasks.items():
        ns = [s["n"] for s in rows]
        result[task] = dict(
            **summary(rows),
            length_mean=statistics.mean(ns),
            length_median=statistics.median(ns),
            length_p95=float(np.quantile(ns, 0.95)),
        )
    return result


def archived_drift(path):
    """Recompute drift using only paired error magnitudes and per-window counts."""
    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) == {"abs_diff", "flips", "matches"}
        err, flips, overlap = z["abs_diff"], z["flips"], z["matches"]
    assert err.shape == (256, 1024) and np.isfinite(err).all() and (err >= 0).all()
    assert flips.shape == overlap.shape == (256,)
    assert ((0 <= flips) & (flips <= 1024)).all()
    assert ((0 <= overlap) & (overlap <= 5120)).all()
    return {
        "mean_abs_logprob": float(err.mean()),
        "p95_abs_logprob": float(np.quantile(err, 0.95)),
        "p99_abs_logprob": float(np.quantile(err, 0.99)),
        "max_abs_logprob": float(err.max()),
        "top1_flip_pct": float(flips.sum() / err.size * 100),
        "top5_overlap_pct": float(overlap.sum() / (5 * err.size) * 100),
    }


def comparison(x, y, details, ranks, tasks, arrays, stats_dir=None, archive_dir=None):
    a, b = details[x], details[y]
    for key in COMMON:
        if ranks[x][0][key] != ranks[y][0][key]:
            raise ValueError(f"Cannot compare {x} and {y} with different {key}")
    assert a["rank0_weight_scale_sha256"] == b["rank0_weight_scale_sha256"]
    assert a["coverage"]["probe_input_sha256"] == b["coverage"]["probe_input_sha256"]
    c = {}
    if "wiki" in a["tasks"] and "wiki" in b["tasks"]:
        c.update(compare_quality(ranks[x], ranks[y]))
        if archive_dir:
            c.update(archived_drift(archive_dir / f"{y}_minus_{x}.npz"))
        else:
            c.update(drift(arrays[x], arrays[y]))
        if stats_dir:
            p, u = arrays[x]
            q, v = arrays[y]
            np.savez_compressed(
                stats_dir / f"{y}_minus_{x}.npz",
                abs_diff=np.abs(p.astype(float) - q),
                flips=(u[..., 0] != v[..., 0]).sum(axis=1),
                matches=(u[..., None] == v[..., None, :]).any(axis=-1).sum(axis=(1, 2)),
            )
    for key in ("throughput", "prefill"):
        if key not in a or key not in b:
            continue
        assert a[key].keys() == b[key].keys()
        for size, u in a[key].items():
            v = b[key][size]
            assert u["prompt_sha256"] == v["prompt_sha256"]
            ratio = u["median_seconds"] / v["median_seconds"]
            c.setdefault(f"{key}_change_pct", {})[size] = 100 * (ratio - 1)
            c.setdefault(f"{key}_latency_change_pct", {})[size] = 100 * (1 / ratio - 1)
            c.setdefault(f"{key}_identical_rank_batches", {})[size] = sum(
                r["output_sha256"] == s["output_sha256"]
                for i, j in zip(ranks[x], ranks[y], strict=True)
                for r, s in zip(i[key][size]["runs"], j[key][size]["runs"], strict=True)
            )
    for task in sorted(tasks[x].keys() & tasks[y].keys()):
        c[task] = generation_delta(tasks[x][task], tasks[y][task])
    return c


def repeated(pairs, ranks, tasks, pair_results):
    if not pairs:
        return {}
    out = {"run_pairs": pairs, "seed": SEED, "draws": NRESAMPLE}
    pairkeys = [f"{y}_minus_{x}" for x, y in pairs]
    if all("delta_nll" in pair_results[k] for k in pairkeys):
        changes = []
        for x, y in pairs:
            left, right = quality_rows(ranks[x]), quality_rows(ranks[y])
            changes.append(
                [
                    [
                        (v["loss"] - u["loss"]) / 1024,
                        100 * (v["hits"] - u["hits"]) / 1024,
                    ]
                    for u, v in zip(left, right, strict=True)
                ]
            )
        mean_diff = np.mean(changes, axis=0)
        lo, hi = interval(mean_diff, block=4)
        nll = float(mean_diff[:, 0].mean())
        out.update(
            nll_delta=nll,
            nll_ci95=[lo[0], hi[0]],
            delta_ppl_pct=math.expm1(nll) * 100,
            top1_delta_pp=float(mean_diff[:, 1].mean()),
            top1_ci95_pp=[lo[1], hi[1]],
        )
        out["nll_ci95_by_block"] = {
            str(size): interval(mean_diff[:, 0], size) for size in (2, 4, 8, 16)
        }
    for key in ("throughput", "prefill"):
        metric = key + "_change_pct"
        if all(metric in pair_results[k] for k in pairkeys):
            out[metric] = {
                size: [pair_results[k][metric][size] for k in pairkeys]
                for size in pair_results[pairkeys[0]][metric]
            }
    for task in TASKS:
        available = [(x, y) for x, y in pairs if task in tasks[x] and task in tasks[y]]
        if not available:
            continue
        shifts = []
        for x, y in available:
            before, after = tasks[x][task], tasks[y][task]
            shifts.append(
                [
                    [
                        100 * (v["correct"] - u["correct"]),
                        v["n"] - u["n"],
                        100 * (v["at_limit"] - u["at_limit"]),
                    ]
                    for u, v in zip(before, after, strict=True)
                ]
            )
        data = np.mean(shifts, axis=0)
        lo, hi = interval(data)
        out[task] = {
            "run_pairs": available,
            "questions": len(data),
            "score_delta_pp": float(data[:, 0].mean()),
            "score_ci95_pp": [lo[0], hi[0]],
            "output_delta_tokens": float(data[:, 1].mean()),
            "output_ci95_tokens": [lo[1], hi[1]],
            "length_limit_delta_pp": float(data[:, 2].mean()),
        }
    return out


def report(root, tags, save=None, archived=False, stats=False, archive_dir=None):
    assert len(set(tags)) == len(tags)
    if stats and archive_dir:
        raise ValueError("Select either fresh or archived logprob data")
    if save:
        save.mkdir(parents=True, exist_ok=True)
    details, contrasts, ranks, arrays, tasks = {}, {}, {}, {}, {}
    for tag in tags:
        ranks[tag], weights = load(root, tag)
        r = ranks[tag][0]
        if "wiki" in r["tasks"] and not archive_dir:
            arrays[tag] = aligned(root, tag, ranks[tag])
        tasks[tag] = {}
        for task in TASKS:
            if task in r["tasks"]:
                data = grades(root / tag, task, len(ranks[tag]), archived)
                tasks[tag][task] = data
                if save and not archived:
                    (save / f"{tag}_{task}_scores.json").write_text(
                        json.dumps(data, allow_nan=False) + "\n"
                    )
        details[tag] = arm(root, tag, ranks[tag], weights, tasks[tag])
    refs = [t for t in tags if details[t]["variant"] in ("base", "control")]
    tests = [t for t in tags if details[t]["variant"] == "port"]
    if len({details[t]["variant"] for t in refs}) > 1:
        raise ValueError("Do not pool same-engine controls with clean baselines")
    for x, y in itertools.combinations(refs + tests, 2):
        contrasts[f"{y}_minus_{x}"] = comparison(
            x, y, details, ranks, tasks, arrays, save if stats else None, archive_dir
        )
    pairs = (
        list(zip(refs, tests, strict=True))
        if refs and tests and len(refs) == len(tests)
        else []
    )
    return {
        "arms": details,
        "contrasts": contrasts,
        "paired": repeated(pairs, ranks, tasks, contrasts),
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Python assertions must be enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("gpu/results"))
    p.add_argument("--tags", nargs="+", default=["base", "port"])
    p.add_argument("--output", type=Path, default=Path("evidence/route_a.json"))
    p.add_argument("--archived-grades", action="store_true")
    p.add_argument("--save-drift", action="store_true")
    p.add_argument("--archived-drift", type=Path)
    args = p.parse_args()
    data = report(
        args.root,
        args.tags,
        args.output.parent,
        args.archived_grades,
        args.save_drift,
        args.archived_drift,
    )
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for label, d in data["arms"].items():
        print(
            label,
            d.get("nll"),
            {task: d[task]["correct"] for task in TASKS if task in d},
            "fp8/bf16 probes",
            d["coverage"]["fp8_calls"],
            d["coverage"]["bf16_calls"],
        )
    print(json.dumps(data["paired"], indent=2))
