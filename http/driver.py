"""Loopback-only CLI server and stock vLLM streaming benchmark client."""

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

VARIANTS = ("base", "port")
CLI = [sys.executable, "-m", "vllm.entrypoints.cli.main"]
URL = "http://127.0.0.1:18381"
PATTERN = r"^(?:language_model[.])?model[.]layers[.](?:[0-9]|[1-3][0-9])[.]attn[.](?:wo_a|wo_b)$"
PROMPTS, CONCURRENCY = 1536, 512
IN, OUT = 16, 128
REPEATS = 3
SEED = 42
ENC = {"targets": {"re:" + PATTERN: "fp8_per_block"}}
GRAPHS = {
    "mode": 0,
    "cudagraph_mode": "FULL_DECODE_ONLY",
    "decode_cudagraph_capture_request_sizes": [
        1,
        4,
        8,
        16,
        24,
        31,
        32,
        64,
        96,
        128,
        256,
    ],
}
FIELDS = ["output_throughput", "request_throughput", "duration"] + [
    f"{stat}_{metric}_ms"
    for stat in ("mean", "p50", "p95", "p99")
    for metric in ("ttft", "itl", "tpot", "e2el")
]


def serve_args():
    return [
        "serve",
        "/model",
        "--host",
        "127.0.0.1",
        "--port",
        "18381",
        "--api-server-count",
        "4",
        "--disable-uvicorn-access-log",
        "--tokenizer-mode",
        "deepseek_v41",
        "--language-model-only",
        "--tensor-parallel-size",
        "1",
        "--data-parallel-size",
        "8",
        "--data-parallel-backend",
        "mp",
        "--data-parallel-address",
        "127.0.0.1",
        "--enable-expert-parallel",
        "--moe-backend",
        "deep_gemm_mega_moe",
        "--quantization-config",
        json.dumps(ENC),
        "--kernel-config",
        '{"linear_backend_per_quant":{"fp8_block_w8a8":"deep_gemm"}}',
        "--engram-config",
        '{"cpu_offload":true,"dp_shared_memory":true}',
        "--kv-cache-dtype",
        "fp8",
        "--kv-cache-memory-bytes",
        str(4 << 30),
        "--max-num-seqs",
        "256",
        "--max-model-len",
        "8192",
        "--max-num-batched-tokens",
        "1344",
        "--seed",
        str(SEED),
        "--dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        "0.93",
        "--no-enable-prefix-caching",
        "--cudagraph-metrics",
        "--compilation-config",
        json.dumps(GRAPHS),
        "--worker-extension-cls",
        "ra_http_worker.OutputProbe",
    ]


def bench_args(root, trial):
    return [
        "bench",
        "serve",
        "--backend",
        "openai",
        "--base-url",
        URL,
        "--endpoint",
        "/v1/completions",
        "--model",
        "/model",
        "--tokenizer",
        "/model",
        "--tokenizer-mode",
        "deepseek_v41",
        "--dataset-name",
        "random",
        "--random-range-ratio",
        "0",
        "--random-input-len",
        str(IN),
        "--random-output-len",
        str(OUT),
        "--seed",
        str(SEED),
        "--temperature",
        "0",
        "--ignore-eos",
        "--extra-body",
        json.dumps({"seed": SEED}),
        "--num-prompts",
        str(PROMPTS),
        "--max-concurrency",
        str(CONCURRENCY),
        "--request-rate",
        "inf",
        "--num-warmups",
        str(CONCURRENCY if trial == 1 else 0),
        "--percentile-metrics",
        "ttft,itl,tpot,e2el",
        "--metric-percentiles",
        "50,95,99",
        "--disable-tqdm",
        "--save-result",
        "--result-dir",
        str(root),
        "--result-filename",
        f"trial{trial}.json",
    ]


def dry_run(variant, root):
    for which, flags in (
        ("server", ["serve", "--help=all"]),
        ("client", ["bench", "serve", "--help"]),
    ):
        with (root / f"{which}_help.txt").open("w") as out:
            subprocess.run(CLI + flags, check=True, stdout=out, timeout=180)
    from ra_http_worker import register
    from vllm.benchmarks.serve import add_cli_args
    from vllm.entrypoints.common.cli_args import (
        make_arg_parser,
        validate_parsed_serve_args,
    )
    from vllm.tokenizers import get_tokenizer
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(serve_args()[1:])
    validate_parsed_serve_args(args)
    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    bench = parser.parse_args(bench_args(root, 1)[2:])
    assert args.data_parallel_size == 8 and args.api_server_count == 4
    assert args.enable_expert_parallel and not args.enable_prefix_caching
    assert bench.num_prompts == PROMPTS and bench.max_concurrency == CONCURRENCY
    get_tokenizer("/model", tokenizer_mode="deepseek_v41")
    register(variant)
    print("RA_HTTP_DRY_OK", variant, flush=True)


def request(rank):
    data = json.dumps(
        {
            "model": "/model",
            "prompt": [100 + rank] * 257,
            "temperature": 0,
            "seed": SEED,
            "max_tokens": 1,
            "ignore_eos": True,
        }
    ).encode()
    req = urllib.request.Request(
        URL + "/v1/completions",
        data=data,
        headers={"Content-Type": "application/json", "X-data-parallel-rank": str(rank)},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        result = json.load(r)
    assert result["usage"]["completion_tokens"] == 1
    return int(result["usage"]["prompt_tokens"])


def ready(server, root, variant):
    end = time.monotonic() + 2400
    while time.monotonic() < end:
        if server.poll() is not None:
            raise RuntimeError(f"Server exited with {server.returncode}")
        try:
            with urllib.request.urlopen(URL + "/health", timeout=4) as r:
                if r.status == 200:
                    break
        except (TimeoutError, OSError):
            pass
        time.sleep(4)
    else:
        raise TimeoutError("Server readiness")
    (root / "probe.ready").touch()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        print("RA_HTTP_PROBE", list(pool.map(request, range(8))), flush=True)
    for rank in range(8):
        record = json.loads((root / f"worker{rank}.json").read_text())
        assert record == {
            "rank": rank,
            "variant": variant,
            "kernel_registered": variant == "port",
        }
        if variant == "port":
            row = json.loads((root / f"handoff{rank}.json").read_text())
            assert row["rank"] == rank and row["m"] >= 32 and row["k"] == 8192
    print("RA_HTTP_READY", variant, flush=True)


def metrics(root, trial):
    row = json.loads((root / f"trial{trial}.json").read_text())
    assert row["completed"] == row["num_prompts"] == PROMPTS and row["failed"] == 0
    assert row["max_concurrency"] == CONCURRENCY
    assert row["total_output_tokens"] == PROMPTS * OUT
    assert math.isclose(row["output_throughput"], PROMPTS * OUT / row["duration"])
    assert "generated_texts" not in row
    assert all(math.isfinite(row[key]) and row[key] >= 0 for key in FIELDS)
    return {
        key: row[key]
        for key in [*FIELDS, "completed", "total_input_tokens", "total_output_tokens"]
    }


def run(variant, root):
    command = CLI + serve_args()
    server = subprocess.Popen(command, start_new_session=True)
    try:
        ready(server, root, variant)
        trials = []
        for trial in range(1, REPEATS + 1):
            assert server.poll() is None
            subprocess.run(CLI + bench_args(root, trial), check=True, timeout=420)
            trials.append(metrics(root, trial))
            print("RA_HTTP_TRIAL", variant, trial, trials[-1], flush=True)
        assert len({r["total_input_tokens"] for r in trials}) == 1
        summary = {
            "variant": variant,
            "trials": trials,
            "median": {
                key: statistics.median(r[key] for r in trials) for key in FIELDS
            },
        }
        (root / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False)
        )
        print("RA_HTTP_DONE", variant, summary["median"], flush=True)
        from retest import repeat_gsm

        repeat_gsm(root, URL)
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=65)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("tag")
    parser.add_argument("action", choices=("check", "run"))
    args = parser.parse_args()
    assert sys.version_info[:3] >= (3, 14, 4)
    assert Path.cwd() == Path("/study")
    assert Path(args.tag).name == args.tag and args.tag not in {".", ".."}
    root = Path("results", args.tag).resolve()
    root.mkdir(exist_ok=False, parents=True)
    os.environ.update(
        RA_HTTP_VARIANT=args.variant,
        RA_HTTP_DIR=str(root),
        PYTHONPATH=f"/study/http:{os.environ['PYTHONPATH']}",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
    )
    for name in ("OPENAI_API_KEY", "VLLM_API_KEY", "WOA_LIB"):
        os.environ.pop(name, None)
    metadata = {
        "variant": args.variant,
        "python": sys.version,
        "serve": serve_args(),
        "clients": [bench_args(root, i) for i in range(1, REPEATS + 1)],
        "model_config_sha256": hashlib.sha256(
            Path("/model/config.json").read_bytes()
        ).hexdigest(),
    }
    (root / "protocol.json").write_text(json.dumps(metadata, indent=2))
    if args.action == "check":
        dry_run(args.variant, root)
    else:
        run(args.variant, root)


if __name__ == "__main__":
    main()
