"""Aggregate completed DP8 runs and compare arms on identical inputs."""

import argparse
import itertools
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def read_ranks(root):
    ranks = [json.loads((root / f"rank{i}.json").read_text()) for i in range(8)]
    for i, r in enumerate(ranks):
        if r["rank"] != i or r["arm"] != root.name:
            raise ValueError(f"Wrong arm/rank in {root}/rank{i}.json")
        for field in ("run_id", "settings", "online", "eligible", "vllm", "torch"):
            if r[field] != ranks[0][field]:
                raise ValueError(f"Inconsistent {field} in {root}/rank{i}.json")
    return ranks


def quality_rows(ranks):
    rows = sorted((x for r in ranks for x in r["quality"]), key=lambda x: x["i"])
    if [x["i"] for x in rows] != list(range(ranks[0]["settings"]["inputs"])):
        raise ValueError("Incomplete or duplicate scores")
    return rows


def aggregate(ranks):
    cfg = ranks[0]["settings"]
    calls = Counter()
    for r in ranks:
        calls.update(r["eager_wo_b_inputs"])
    report = {
        "arm": ranks[0]["arm"],
        "settings": cfg,
        "init_max_sec": max(r["init_sec"] for r in ranks),
        "online_per_rank": ranks[0]["online"],
        "eligible_per_rank": ranks[0]["eligible"],
        "eager_wo_b_inputs_total": calls,
    }
    if "quality" in cfg["tasks"]:
        rows = quality_rows(ranks)
        tokens = sum(x["tokens"] for x in rows)
        loss = math.fsum(x["loss"] for x in rows) / tokens
        report["quality"] = {
            "tokens": tokens,
            "nll": loss,
            "ppl": math.exp(loss),
            "top1": sum(x["hits"] for x in rows) / tokens,
        }
    if "throughput" in cfg["tasks"]:
        report["throughput"] = {}
        for batch in cfg["batches"]:
            runs = [r["throughput"][str(batch)]["runs"] for r in ranks]
            if any(len(seq) != cfg["repeats"] for seq in runs):
                raise ValueError("Missing timing iterations")
            durations = [
                max(x["seconds"] for x in step) for step in zip(*runs, strict=True)
            ]
            tokens = batch * cfg["world"] * cfg["decode_len"]
            report["throughput"][str(batch)] = {
                "seconds": durations,
                "output_tokens_per_run": tokens,
                "median_seconds": statistics.median(durations),
                "median_output_tok_s": statistics.median(tokens / t for t in durations),
                "ranks_with_stable_greedy_outputs": sum(
                    len({x["output_sha256"] for x in seq}) == 1 for seq in runs
                ),
            }
    return report


def summarize(root):
    return aggregate(read_ranks(root))


def compare(left, right):
    cfg = left[0]["settings"]
    if cfg != right[0]["settings"]:
        raise ValueError("Benchmark settings or input digest differ")
    a, b = aggregate(left), aggregate(right)
    delta = {}
    if "quality" in cfg["tasks"]:
        pairs = list(zip(quality_rows(left), quality_rows(right), strict=True))
        if any(
            x["sha256"] != y["sha256"] or x["tokens"] != y["tokens"] for x, y in pairs
        ):
            raise ValueError("Mismatched prompt pairs")
        delta["quality"] = {
            "nll_delta": b["quality"]["nll"] - a["quality"]["nll"],
            "top1_delta_pp": 100 * (b["quality"]["top1"] - a["quality"]["top1"]),
            "paired_prompts": len(pairs),
            "prompts_with_lower_nll": sum(y["loss"] < x["loss"] for x, y in pairs),
            "prompts_with_higher_nll": sum(y["loss"] > x["loss"] for x, y in pairs),
            "max_abs_prompt_nll_delta": max(
                abs(y["loss"] - x["loss"]) / x["tokens"] for x, y in pairs
            ),
        }
    if "throughput" in cfg["tasks"]:
        delta["throughput"] = {}
        for batch in a["throughput"]:
            matched = 0
            for x, y in zip(left, right, strict=True):
                lrun, rrun = x["throughput"][batch], y["throughput"][batch]
                if lrun["prompt_sha256"] != rrun["prompt_sha256"]:
                    raise ValueError("Mismatched throughput prompts")
                matched += sum(
                    m["output_sha256"] == n["output_sha256"]
                    for m, n in zip(lrun["runs"], rrun["runs"], strict=True)
                )
            ratio = (
                b["throughput"][batch]["median_output_tok_s"]
                / a["throughput"][batch]["median_output_tok_s"]
            )
            delta["throughput"][batch] = {
                "median_output_tok_s_delta_pct": 100 * (ratio - 1),
                "identical_rank_batches": matched,
                "rank_batches": cfg["world"] * cfg["repeats"],
            }
    return delta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--arms", default="A,B,C,D", help="Comma-separated completed runs")
    a = p.parse_args()
    arms = {name: read_ranks(a.results / name) for name in a.arms.split(",")}
    result = {
        "arms": {name: aggregate(r) for name, r in arms.items()},
        "deltas": {
            f"{b}_minus_{a}": compare(arms[a], arms[b])
            for a, b in itertools.combinations(arms, 2)
        },
    }
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
