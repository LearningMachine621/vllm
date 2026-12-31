"""Check matched streaming benchmarks and summarize the medians per server."""

import argparse
import json
import statistics
from pathlib import Path

from driver import (
    CONCURRENCY,
    FIELDS,
    IN,
    OUT,
    PROMPTS,
    REPEATS,
    SEED,
    bench_args,
    metrics,
    serve_args,
)


def load(path):
    return json.loads(path.read_bytes())


def verify(root, variant):
    protocol = load(root / "protocol.json")
    assert protocol["variant"] == variant and protocol["serve"] == serve_args()
    assert len(protocol["clients"]) == REPEATS
    for i, cmd in enumerate(protocol["clients"], 1):
        spec = cmd.copy()
        spec[spec.index("--result-dir") + 1] = "."
        assert spec == bench_args(Path("."), i)
    captures, probes = [], []
    for rank in range(8):
        record = load(root / f"worker{rank}.json")
        assert record == {
            "variant": variant,
            "rank": rank,
            "kernel_registered": variant == "port",
        }
        probe = root / f"handoff{rank}.json"
        graph = root / f"capture{rank}.json"
        if variant == "base":
            assert not probe.exists() and not graph.exists()
        else:
            m = load(probe)
            assert m["rank"] == rank and m["kernel_registered"] and m["k"] == 8192
            assert m["stride"] == [1, ((m["m"] + 3) // 4) * 4]
            probes.append(m["m"])
            if graph.is_file():
                g = load(graph)
                assert g["rank"] == rank and g["kernel_registered"] and g["k"] == 8192
                captures.append(g["m"])
    rows = [metrics(root, i + 1) for i in range(REPEATS)]
    for idx in range(1, REPEATS + 1):
        row = load(root / f"trial{idx}.json")
        assert row["backend"] == "openai" and row["model_id"] == "/model"
        assert row["request_rate"] == "inf"
    assert len({r["total_input_tokens"] for r in rows}) == 1
    med = {k: statistics.median(r[k] for r in rows) for k in FIELDS}
    assert {"variant": variant, "median": med, "trials": rows} == load(
        root / "summary.json"
    )
    return {
        "python": protocol["python"],
        "model_config_sha256": protocol["model_config_sha256"],
        "warmup_prefill_marker_rows": probes,
        "capture_marker_rows": captures,
        "received_input_tokens_per_request": rows[0]["total_input_tokens"] / PROMPTS,
        "median": med,
        "trials": rows,
    }


def compare(base, port):
    x = verify(base, "base")
    y = verify(port, "port")
    for k in ("python", "model_config_sha256", "received_input_tokens_per_request"):
        if x[k] != y[k]:
            raise ValueError("Mismatched " + k)
    return {
        "prompts_per_trial": PROMPTS,
        "concurrency_limit": CONCURRENCY,
        "target_input_tokens": IN,
        "output_tokens": OUT,
        "seed": SEED,
        "base": x,
        "port": y,
        "relative_change_pct": {
            k: (y["median"][k] / x["median"][k] - 1) * 100 if x["median"][k] else None
            for k in FIELDS
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("port", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.base, args.port), indent=2, allow_nan=False))
