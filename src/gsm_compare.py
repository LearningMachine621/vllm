"""Score paired GSM8K runs without model dependencies or stored completions."""

import argparse
import itertools
import json
import math
from pathlib import Path
from statistics import NormalDist


def wilson(k, n, level=0.95):
    """Two-sided Wilson interval for a binomial proportion."""
    z = NormalDist().inv_cdf(0.5 + level / 2)
    p = k / n
    center = p + z * z / (2 * n)
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    denom = 1 + z * z / n
    return [max(0, (center - half) / denom), min(1, (center + half) / denom)]


def read_arm(path):
    ranks = [json.loads((path / f"rank{r}.json").read_text()) for r in range(8)]
    config = ranks[0]["config"]
    rows = []
    for rank, record in enumerate(ranks):
        if (
            record["rank"] != rank
            or record["arm"] != path.name
            or record["run_id"] != ranks[0]["run_id"]
            or record["config"] != config
            or record["online"] != ranks[0]["online"]
            or record["eligible"] != ranks[0]["eligible"]
        ):
            raise ValueError(f"Mismatched rank {rank} in {path}")
        for row in record["rows"]:
            if row["i"] % 8 != rank or type(row["correct"]) is not bool:
                raise ValueError(f"Invalid item in {path}/rank{rank}.json")
            rows.append(row)
    rows.sort(key=lambda x: x["i"])
    if [r["i"] for r in rows] != list(range(config["samples"])):
        raise ValueError(f"Incomplete or duplicate results in {path}")
    return config, rows


def summary(rows):
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    return {
        "count": n,
        "correct": k,
        "accuracy": k / n,
        "accuracy_wilson_95": wilson(k, n),
        "unparsed": sum(not r["parsed"] for r in rows),
        "length_limit": sum(r["at_limit"] for r in rows),
    }


def paired(before, after):
    gained = lost = same = 0
    for a, b in zip(before, after, strict=True):
        if a["i"] != b["i"] or a["prompt_sha256"] != b["prompt_sha256"]:
            raise ValueError("Prompt pairing failed")
        gained += b["correct"] and not a["correct"]
        lost += a["correct"] and not b["correct"]
        same += a["output_sha256"] == b["output_sha256"]
    n = len(before)
    discordant = gained + lost
    tail = sum(math.comb(discordant, i) for i in range(min(gained, lost) + 1))
    # Approximate simultaneous bounds on p(gain) and p(loss). Using separate
    # 97.5% Wilson intervals avoids a zero-width interval on a perfect tie.
    gain_lo, gain_hi = wilson(gained, n, 0.975)
    loss_lo, loss_hi = wilson(lost, n, 0.975)
    return {
        "count": n,
        "gained": gained,
        "lost": lost,
        "identical_output_hashes": same,
        "accuracy_delta_pp": 100 * (gained - lost) / n,
        "delta_bonferroni_wilson_95_pp": [
            100 * (gain_lo - loss_hi),
            100 * (gain_hi - loss_lo),
        ],
        "mcnemar_exact_two_sided_p": min(1.0, (2 * tail) / (1 << discordant)),
    }


def report(root, arms):
    data = {name: read_arm(root / name) for name in arms}
    config = data[arms[0]][0]
    if any(c != config for c, _ in data.values()):
        raise ValueError("Mismatched prompts, sampling, or runtime configuration")
    return {
        "config": config,
        "arms": {name: summary(rows) for name, (_, rows) in data.items()},
        "paired": {
            f"{b}_minus_{a}": paired(data[a][1], data[b][1])
            for a, b in itertools.combinations(arms, 2)
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results/gsm"))
    p.add_argument("--arms", default="A,B,C,D")
    args = p.parse_args()
    print(
        json.dumps(
            report(args.results, args.arms.split(",")), allow_nan=False, indent=2
        )
    )
