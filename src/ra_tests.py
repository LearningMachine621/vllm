"""Offline tests with synthetic records only. No model or GPUs required."""

import importlib.util
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import ra_analyze as a
from questions import DIGEST, groups


def fixtures(world):
    """Build matched fake data. Each candidate takes half as long as a reference."""
    root = Path("synthetic_records")
    records = {}
    names = [f"model.layers.{i}.attn.wo_{q}" for i in range(40) for q in "ab"]
    for tag in ("A", "B"):
        folder = root / tag
        records[folder / "weights.json"] = {k: ["0" * 64, "1" * 64] for k in names}
        for rank in range(world):
            coverage = {
                str(n): {
                    "prompt_sha256": str(rank),
                    "rows": [
                        [p, n, "fp8" if n >= 32 and tag == "B" else "bf16"]
                        for p in names
                        if p.endswith(".wo_b")
                    ],
                }
                for n in [31, 32]
            }
            records[folder / f"coverage{rank}.json"] = coverage
            measure = {
                "prompt_sha256": str(rank),
                "runs": [
                    {
                        "seconds": (rank + 1) * (2 if tag == "A" else 1),
                        "output_sha256": "test",
                    }
                ]
                * 2,
            }
            records[folder / f"rank{rank}.json"] = {
                "rank": rank,
                "tag": tag,
                "variant": "port" if tag == "B" else "base",
                "scope": "output",
                "settings": {
                    "protocol": "sm90-wo-a-b-v1",
                    "world": world,
                    "inputs": 256,
                    "datasets": DIGEST,
                    "targets": r"model[.]layers[.][0-9]+[.]attn[.]wo_[ab]",
                    "batches": [32],
                    "extra_prefill": [512],
                    "prompt_len": 2,
                    "decode_len": 64,
                    "repeats": 2,
                    "probe_sizes": [31, 32],
                },
                "tasks": ["wiki", "perf", "coverage"],
                "coverage_sha256": a.digest(coverage),
                "kernel_check": {
                    "online": 80,
                    "layers": names,
                    "kernels": {"DeepGemmFp8BlockLinearKernel": 80},
                },
                "checks": {"min_m": 32, "max_m": 0},
                "quality": [
                    {
                        "i": i,
                        "tokens": 1024,
                        "loss": 1024 if tag == "A" else 1152,
                        "hits": 555,
                        "sha256": str(i),
                    }
                    for i in range(rank, 256, world)
                ],
                "throughput": {"32": measure},
                "prefill": {"512": measure},
                "python": "3.14.10",
                "torch": "x",
                "device": "synthetic",
                "eligible_python": False,
                "init_sec": 42,
                "peak_init_mib": 50,
                "peak_run_mib": 50,
            }
    return root, records


class Review(unittest.TestCase):
    def test_paired(self):
        for world in (4, 8):
            root, data = fixtures(world)
            with (
                patch.object(a, "read", side_effect=data.__getitem__),
                patch.object(a, "archived_drift", return_value={}),
            ):
                result = a.report(root, ["B", "A"], archive_dir=Path("."))
            a0 = result["arms"]["A"]
            b0 = result["arms"]["B"]
            self.assertEqual(a0["coverage"]["bf16_calls"], 80 * world)
            self.assertEqual(b0["coverage"]["fp8_calls"], 40 * world)
            self.assertEqual(b0["throughput"]["32"]["output_tokens_per_sec"], 32 * 64)
            self.assertEqual(a0["prefill"]["512"]["input_tokens_per_sec"], 256)
            self.assertEqual(result["paired"]["nll_delta"], 0.125)
            self.assertEqual(result["paired"]["throughput_change_pct"]["32"], [100])
            self.assertEqual(result["paired"]["prefill_change_pct"]["512"], [100])
            json.dumps(result, allow_nan=False)

    def test_alignment(self):
        for issue in ("timing", "weights", "hooks", "labels"):
            root, data = fixtures(4)
            if issue == "timing":
                data[root / "B/rank1.json"]["throughput"]["32"]["prompt_sha256"] = "x"
            elif issue == "weights":
                next(iter(data[root / "B/weights.json"].values()))[0] = "9" * 64
            elif issue == "hooks":
                r = data[root / "B/coverage0.json"]
                r["32"]["rows"][0][2] = "bf16"
                data[root / "B/rank0.json"]["coverage_sha256"] = a.digest(r)
            else:
                data[root / "B/rank1.json"]["quality"][0]["sha256"] = "x"
            with (
                patch.object(a, "read", side_effect=data.__getitem__),
                patch.object(a, "archived_drift", return_value={}),
                self.assertRaises((AssertionError, ValueError)),
            ):
                a.report(root, ["A", "B"], archive_dir=Path("."))

    def test_grading(self):
        for world in (4, 8):
            for batch, n in ((12, 500), (32, 1319)):
                parts = [list(groups(n, r, batch, world)) for r in range(world)]
                self.assertEqual(len({tuple(map(len, part)) for part in parts}), 1)
                self.assertEqual(
                    sorted(j for p in parts for rows in p for j in rows if j < n),
                    list(range(n)),
                )

    def test_paired_tasks(self):
        left = [
            {"correct": j % 2 == 0, "n": j + 2, "at_limit": False} for j in range(8)
        ]
        right = [dict(r, correct=True, n=r["n"] + 3) for r in left]
        tasks = {
            "A": {"gsm": left},
            "B": {"gsm": right},
            "A2": {"gsm": left},
            "B2": {"gsm": left},
        }
        result = a.repeated(
            [("A", "B"), ("A2", "B2")], {}, tasks, {"B_minus_A": {}, "B2_minus_A2": {}}
        )
        self.assertEqual(result["gsm"]["score_delta_pp"], 25)
        self.assertEqual(result["gsm"]["questions"], 8)
        self.assertEqual(result["gsm"]["output_delta_tokens"], 1.5)

    def test_archived(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(256, 1024)).astype(np.float32)
        y = rng.normal(size=(256, 1024)).astype(np.float32)
        u = np.broadcast_to(np.arange(5), (256, 1024, 5))
        v = u + rng.integers(0, 3, size=(256, 1024, 1))
        d = {
            "abs_diff": np.abs(x.astype(float) - y),
            "flips": (u[..., 0] != v[..., 0]).sum(axis=1),
            "matches": (u[..., None] == v[..., None, :]).any(axis=-1).sum(axis=(1, 2)),
        }
        with io.BytesIO() as buffer:
            np.savez_compressed(buffer, **d)
            buffer.seek(0)
            self.assertEqual(a.archived_drift(buffer), a.drift((x, u), (y, v)))

    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "optional PyTorch CPU hook check"
    )
    def test_hooks(self):
        import torch

        from ra_eval import HandoffMonitor

        class QA:
            def __init__(self, m):
                self.data = torch.empty((m, 8192), dtype=torch.float8_e4m3fn)
                self.scale = torch.empty_strided(
                    (m, 64), (1, (m + 3) // 4 * 4), dtype=torch.float32
                )

            def flatten(self):
                return self

        monitor = HandoffMonitor()
        monitor._ra_modules = {f"{i}.attn.wo_b": torch.nn.Identity() for i in range(40)}
        with patch.dict(
            sys.modules,
            {
                "vllm.model_executor.layers.fusion.quant_activation": SimpleNamespace(
                    QuantizedActivation=QA
                )
            },
        ):
            self.assertEqual(monitor.ra_observe(), 40)
            inputs = (QA(35), torch.empty((31, 8192), dtype=torch.bfloat16))
            for m in monitor._ra_modules.values():
                for x in inputs:
                    m(x)
            calls = monitor.ra_unobserve()
            self.assertEqual([row[-1] for row in calls], ["fp8", "bf16"] * 40)
            for m in monitor._ra_modules.values():
                m(None)
            self.assertEqual(len(calls), 80)


if __name__ == "__main__":
    unittest.main()
