"""Offline tests of the HTTP harness. These tests do not launch a server or CUDA."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import compare
import driver
import ra_http_worker


def write(path, obj):
    path.write_text(json.dumps(obj))


def fixture(root, variant):
    root.mkdir()
    write(
        root / "protocol.json",
        {
            "variant": variant,
            "serve": driver.serve_args(),
            "python": "test",
            "clients": [driver.bench_args(root, i + 1) for i in range(3)],
            "model_config_sha256": "test",
        },
    )
    for rank in range(8):
        record = {
            "variant": variant,
            "rank": rank,
            "kernel_registered": variant == "port",
        }
        write(root / f"worker{rank}.json", record)
        if variant == "port":
            write(root / f"capture{rank}.json", dict(record, m=64, k=8192))
            write(
                root / f"handoff{rank}.json",
                dict(record, m=257, k=8192, stride=[1, 260]),
            )
    rows = []
    for i in (1, 2, 3):
        row = dict.fromkeys(driver.FIELDS, float(i))
        row.update(
            num_prompts=driver.PROMPTS,
            completed=driver.PROMPTS,
            failed=0,
            backend="openai",
            model_id="/model",
            request_rate="inf",
            max_concurrency=driver.CONCURRENCY,
            total_input_tokens=driver.PROMPTS * driver.IN,
            total_output_tokens=driver.PROMPTS * driver.OUT,
            output_throughput=driver.PROMPTS * driver.OUT / i,
        )
        write(root / f"trial{i}.json", row)
        rows.append(driver.metrics(root, i))
    write(
        root / "summary.json",
        {
            "variant": variant,
            "trials": rows,
            "median": {k: rows[1][k] for k in driver.FIELDS},
        },
    )


class HTTPTests(unittest.TestCase):
    def test_pair(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            base, port = Path(temp) / "b", Path(temp) / "p"
            fixture(base, "base")
            fixture(port, "port")
            self.assertTrue(
                all(
                    x == 0
                    for x in compare.compare(base, port)["relative_change_pct"].values()
                )
            )
            path = port / "trial3.json"
            write(path, {**compare.load(path), "failed": 1})
            with self.assertRaises(AssertionError):
                compare.compare(base, port)

    def test_observer_unhooks_before_timing(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            path = Path(temp)
            worker = SimpleNamespace(
                vllm_config=SimpleNamespace(
                    parallel_config=SimpleNamespace(data_parallel_rank=1)
                )
            )
            cuda = SimpleNamespace(capture=True)
            torch = SimpleNamespace(
                cuda=SimpleNamespace(is_current_stream_capturing=lambda: cuda.capture),
                float8_e4m3fn="fp8",
                float32="fp32",
            )

            class Dummy:
                shape = (257, 8192)
                dtype = "fp8"

                def view(self, _):
                    return self

                def numel(self):
                    return 8192 * 257

                def __ne__(self, _):
                    return self

                def sum(self):
                    return self

                def item(self):
                    return 0

                def flatten(self, _):
                    return self

            class Scales(Dummy):
                shape = (257, 64)
                dtype = "fp32"

                def numel(self):
                    return 64 * 257

                def stride(self):
                    return (1, 260)

            torch.uint8 = "u8"
            fake = SimpleNamespace(
                per_token_group_quant_fp8=lambda *a, **kw: (Dummy(), Scales())
            )

            def project(*args):
                return SimpleNamespace(
                    data=Dummy(),
                    scale=Scales(),
                )

            ops = SimpleNamespace(_sm90_wo_a=project)
            with (
                patch.dict(
                    "sys.modules",
                    {
                        "torch": torch,
                        "vllm.model_executor.layers.quantization.utils.fp8_utils": fake,
                    },
                ),
                patch.dict(os.environ, RA_HTTP_VARIANT="port", RA_HTTP_DIR=str(path)),
                patch.object(ra_http_worker, "register", return_value=ops),
            ):
                ra_http_worker.OutputProbe.init_worker_extension(worker)
                ops._sm90_wo_a()
                self.assertTrue((path / "capture1.json").exists())
                self.assertFalse((path / "handoff1.json").exists())
                cuda.capture = False
                (path / "probe.ready").touch()
                for i in range(40):
                    self.assertIsNot(ops._sm90_wo_a, project)
                    layer = SimpleNamespace(
                        wo_a=SimpleNamespace(
                            prefix=f"layer{i}", grouped_forward=lambda *a, **k: Dummy()
                        ),
                        rotary_emb=SimpleNamespace(cos_sin_cache=None),
                        _einsum_recipe=(1, 128, 128),
                    )
                    ops._sm90_wo_a(layer, None, None)
                self.assertEqual(
                    len(compare.load(path / "handoff1.json")["layers"]), 40
                )
                self.assertEqual(
                    compare.load(path / "handoff1.json")["stride"], [1, 260]
                )
                self.assertIs(ops._sm90_wo_a, project)


if __name__ == "__main__":
    unittest.main()
