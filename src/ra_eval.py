"""DSv4.1-Flash TP1 with DP4/EP4 or DP8/EP8, only wo_a and wo_b reblocked on clean main."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from questions import (
    DIGEST,
    GSM_STOP,
    final_box,
    groups,
    gsm_data,
    gsm_value,
    math_data,
)

PATTERN = r"^(?:language_model[.])?model[.]layers[.](?:[0-9]|[1-3][0-9])[.]attn[.](?:wo_a|wo_b)$"
COUNT = 80
WORLD = int(os.environ.get("WORLD_SIZE", "8"))
PROTOCOL = "sm90-wo-a-b-v1"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def write_json(path, data):
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    stage.replace(path)


def load_inputs(path, samples):
    docs = []
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            ids = json.loads(line)["ids"]
            if (
                not isinstance(ids, list)
                or len(ids) < 2
                or not all(type(t) is int and 0 <= t < 129280 for t in ids)
            ):
                raise ValueError(f"Invalid input at sample {len(docs)}")
            docs.append(ids)
            if len(docs) == samples:
                break
    if not docs:
        raise ValueError("Empty input corpus")
    return docs


def make_prompts(docs, rank, batch, size):
    prompts = []
    for i in range(batch):
        j = i * WORLD + rank
        ids = docs[j % len(docs)]
        # Vary successive windows when the batch is larger than the input set.
        start = (j // len(docs) * size) % max(1, len(ids) - size + 1)
        window = ids[start : start + size]
        if len(window) < size:
            window = (window * math.ceil(size / len(window)))[:size]
        prompts.append({"prompt_token_ids": window})
    return prompts


def tensor_digest(t):
    return hashlib.sha256(
        t.detach().contiguous().view(torch.uint8).cpu().numpy()
    ).hexdigest()


class HandoffMonitor:
    """Worker extension. All inspection runs outside the measured steps."""

    def ra_inventory(self, hash_weights):
        from vllm.model_executor.layers.quantization.online.fp8 import (
            Fp8PerBlockOnlineLinearMethod,
        )

        self._ra_modules = {}
        backend = Counter()
        hashes = {}
        for path, layer in self.model_runner.model.named_modules():
            method = getattr(layer, "quant_method", None)
            if not isinstance(method, Fp8PerBlockOnlineLinearMethod):
                continue
            name = getattr(layer, "prefix", None) or path
            assert re.fullmatch(PATTERN, name), name
            assert name not in self._ra_modules
            self._ra_modules[name] = layer
            backend[type(method.fp8_linear).__name__] += 1
            assert layer.weight.dtype == torch.float8_e4m3fn
            assert tuple(layer.weight_block_size) == (128, 128)
            assert not hasattr(layer, "weight_scale")
            assert layer.weight_scale_inv.dtype == torch.float32
            if name.endswith(".wo_a"):
                assert tuple(layer.weight.shape) == (8, 1024, 4096)
                assert tuple(layer.weight_scale_inv.shape) == (8, 8, 32)
            else:
                assert tuple(layer.weight.shape) == (5120, 8192)
                assert tuple(layer.weight_scale_inv.shape) == (40, 64)
            if hash_weights:
                hashes[name] = [
                    tensor_digest(t) for t in (layer.weight, layer.weight_scale_inv)
                ]
        assert backend == {"DeepGemmFp8BlockLinearKernel": COUNT}, backend
        names = sorted(self._ra_modules)
        assert len({name.split(".layers.")[-1] for name in names}) == COUNT
        return {"online": len(names), "kernels": dict(backend), "layers": names}, hashes

    def ra_fallback(self, enabled):
        # Eager-only within-process control. It cannot change captured graphs.
        if enabled:
            self._ra_original = {
                name: mod.requires_unquantized_input
                for name, mod in self._ra_modules.items()
            }
            assert not any(self._ra_original.values())
        for name, mod in self._ra_modules.items():
            mod.requires_unquantized_input = (
                True if enabled else self._ra_original[name]
            )
        return len(self._ra_modules)

    def ra_observe(self):
        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
        )

        assert not getattr(self, "_ra_handles", None)
        self._ra_samples = []
        self._ra_handles = []

        def hook(name):
            def record(_module, args):
                x = args[0]
                if isinstance(x, QuantizedActivation):
                    qa = x.flatten()
                    m, k = qa.data.shape
                    assert k == 8192 and qa.data.dtype == torch.float8_e4m3fn
                    assert qa.data.is_contiguous()
                    assert qa.scale.dtype == torch.float32
                    assert tuple(qa.scale.shape) == (m, 64)
                    assert qa.scale.stride(1) == ((m + 3) // 4) * 4
                    assert m == 1 or qa.scale.stride(0) == 1
                    kind = "fp8"
                else:
                    m, k = x.shape
                    assert k == 8192 and x.dtype == torch.bfloat16
                    kind = "bf16"
                self._ra_samples.append([name, int(m), kind])

            return record

        for name, layer in self._ra_modules.items():
            if name.endswith(".wo_b"):
                self._ra_handles.append(layer.register_forward_pre_hook(hook(name)))
        return len(self._ra_handles)

    def ra_unobserve(self):
        for handle in self._ra_handles:
            handle.remove()
        self._ra_handles.clear()
        return self._ra_samples


def build(args):
    from vllm import LLM

    sizes = sorted({1, 4, 8, 16, 24, 31, 32, 64, 96, *args.batches})
    return LLM(
        model=args.model,
        tokenizer_mode="deepseek_v41",
        tensor_parallel_size=1,
        data_parallel_size=WORLD,
        enable_expert_parallel=True,
        moe_backend="deep_gemm_mega_moe",
        kernel_config={"linear_backend_per_quant": {"fp8_block_w8a8": "deep_gemm"}},
        distributed_executor_backend="external_launcher",
        language_model_only=True,
        kv_cache_dtype="fp8",
        kv_cache_memory_bytes=args.kv_mib << 20,
        cpu_offload_gb=args.cpu_offload_gb,
        max_num_seqs=max(sizes),
        max_model_len=8192,
        max_num_batched_tokens=args.max_batched,
        seed=42,
        dtype="bfloat16",
        gpu_memory_utilization=0.93,
        enable_prefix_caching=False,
        speculative_config=None,
        disable_log_stats=False,
        cudagraph_metrics=not args.eager,
        engram_config={"cpu_offload": True, "dp_shared_memory": True},
        worker_extension_cls="ra_eval.HandoffMonitor",
        quantization_config={"targets": {"re:" + PATTERN: "fp8_per_block"}},
        enforce_eager=args.eager,
        compilation_config={"mode": 0, "cudagraph_mode": "NONE"}
        if args.eager
        else {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": sizes,
        },
    )


def rpc(llm, name, *args):
    (res,) = llm.collective_rpc(name, args=args)
    return res


def check_handoff(llm, docs, rank, group, args, root, active):
    from vllm import SamplingParams

    sp = SamplingParams(
        temperature=0, seed=42, max_tokens=1, prompt_logprobs=1, detokenize=False
    )
    report = {}
    for size in args.probe_sizes:
        prompts = make_prompts(docs, rank, 1, size)
        assert rpc(llm, "ra_observe") == 40
        try:
            dist.barrier(group=group)
            (out,) = llm.generate(prompts, sp, use_tqdm=False)
            assert list(out.prompt_token_ids) == prompts[0]["prompt_token_ids"]
        finally:
            rows = rpc(llm, "ra_unobserve")
        report[str(size)] = {"prompt_sha256": digest(prompts), "rows": rows}
        write_json(root / f"coverage{rank}.json", report)
        if rank == 0:
            print(
                "COVERAGE",
                size,
                dict(Counter((m, kind) for _, m, kind in rows)),
                flush=True,
            )
    for size, d in report.items():
        rows = d["rows"]
        assert len({name for name, _, _ in rows}) == 40, (size, len(rows))
        for name, m, kind in rows:
            ok = active and m >= args.min_m and (not args.max_m or m <= args.max_m)
            assert ok == (kind == "fp8"), (size, name, m, kind, ok)
    if active:
        assert any(kind == "fp8" for d in report.values() for _, _, kind in d["rows"])
    return report


def score_windows(llm, docs, rank, group, root):
    from vllm import SamplingParams

    params = SamplingParams(
        temperature=0,
        seed=42,
        max_tokens=1,
        prompt_logprobs=5,
        detokenize=False,
        skip_special_tokens=False,
    )
    scores = []
    logp = []
    top = []
    for start in range(0, len(docs), WORLD):
        i = start + rank
        ids = docs[i % len(docs)]
        dist.barrier(group=group)
        (out,) = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
        assert list(out.prompt_token_ids) == ids and len(out.prompt_logprobs) == len(
            ids
        )
        if i >= len(docs):
            continue
        vals = []
        best = []
        for t, row in zip(ids[1:], out.prompt_logprobs[1:], strict=True):
            val = float(row[t].logprob)
            assert math.isfinite(val) and len(row) >= 5
            # Deterministic handling for ties. Use model ranks then token ID.
            order = sorted(
                row,
                key=lambda x: (
                    row[x].rank if row[x].rank is not None else math.inf,
                    -row[x].logprob,
                    x,
                ),
            )[:5]
            vals.append(val)
            best.append(order)
        scores.append(
            {
                "i": i,
                "sha256": digest(ids),
                "tokens": len(vals),
                "loss": -math.fsum(vals),
                "hits": sum(
                    t == pred[0] for t, pred in zip(ids[1:], best, strict=True)
                ),
            }
        )
        logp.append(vals)
        top.append(best)
        if rank == 0 and start % 64 == 0:
            print("WINDOW", start, flush=True)
    np.savez_compressed(
        root / f"aligned{rank}.npz",
        logp=np.array(logp, dtype=np.float32),
        top5=np.array(top, dtype=np.int32),
        i=[s["i"] for s in scores],
    )
    return scores


def run_generation(llm, task, rank, group, root):
    from vllm import SamplingParams

    gsm = task == "gsm"
    prompts = gsm_data() if gsm else math_data()
    sp = SamplingParams(
        temperature=0,
        seed=42,
        max_tokens=256 if gsm else 4096,
        stop=GSM_STOP if gsm else None,
    )
    dataset = []
    tk = llm.get_tokenizer()
    for idxs in groups(len(prompts), rank, 32 if gsm else 12, WORLD):
        texts = [prompts[i % len(prompts)][0] for i in idxs]
        if gsm:
            request = texts
        else:
            request = [
                {
                    "prompt_token_ids": tk.apply_chat_template(
                        [{"role": "user", "content": text}],
                        add_generation_prompt=True,
                        tokenize=True,
                        enable_thinking=False,
                    )
                }
                for text in texts
            ]
        dist.barrier(group=group)
        out = llm.generate(request, sp, use_tqdm=False)
        for i, y in zip(idxs, out, strict=True):
            if i >= len(prompts):
                continue
            answer = y.outputs[0]
            assert y.finished and answer.finish_reason in ("length", "stop")
            rec = {
                "i": i,
                "prompt_sha256": digest(list(y.prompt_token_ids)),
                "output_sha256": digest(list(answer.token_ids)),
                "input_n": len(y.prompt_token_ids),
                "n": len(answer.token_ids),
                "at_limit": answer.finish_reason == "length",
            }
            if gsm:
                pred = gsm_value(answer.text)
                rec.update(parsed=pred != -9999999, correct=bool(pred == prompts[i][1]))
            else:
                box = final_box(answer.text)
                rec.update(box=box if box and len(box) <= 2048 else None)
            dataset.append(rec)
        write_json(root / f"{task}{rank}.json", dataset)
        if rank == 0:
            print("GEN", task, idxs[-1], len(prompts), flush=True)
    dist.barrier(group=group)


def timed(llm, docs, rank, group, args, prefill=False):
    from vllm import SamplingParams

    output = 1 if prefill else args.decode_len
    sp = SamplingParams(
        temperature=0, seed=42, ignore_eos=True, max_tokens=output, detokenize=False
    )
    results = {}
    for n in args.extra_prefill if prefill else args.batches:
        count, size = (1, n) if prefill else (n, args.prompt_len)
        prompts = make_prompts(docs, rank, count, size)
        records = []
        for repeat in range(-args.warmup, args.repeats):
            torch.cuda.synchronize()
            dist.barrier(group=group)
            start = time.perf_counter()
            out = llm.generate(prompts, sp, use_tqdm=False)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            outputs = [list(r.outputs[0].token_ids) for r in out]
            assert len(outputs) == count and all(len(x) == output for x in outputs)
            if repeat >= 0:
                records.append({"seconds": elapsed, "output_sha256": digest(outputs)})
        results[str(n)] = {"prompt_sha256": digest(prompts), "runs": records}
        if rank == 0:
            print("TIMED", "prefill" if prefill else "decode", n, flush=True)
    return results


def csv_ints(s):
    xs = [int(x) for x in s.split(",")]
    if min(xs) < 1 or len(set(xs)) != len(xs):
        raise argparse.ArgumentTypeError(s)
    return xs


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="/model")
    p.add_argument("--scope", choices=["output"], default="output")
    p.add_argument("--variant", choices=["base", "port"], required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--tasks", default="perf,wiki,gsm,math,coverage")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--same-engine-control", metavar="TAG")
    p.add_argument("--min-m", type=int, default=32)
    p.add_argument("--max-m", type=int, default=0)
    p.add_argument("--probe-sizes", type=csv_ints, default="31,32,96,512,1025,1344")
    p.add_argument("--max-batched", type=int, default=1344)
    p.add_argument("--cpu-offload-gb", type=float, default=0.0)
    p.add_argument("--kv-mib", type=int, default=4096)
    p.add_argument("--batches", type=csv_ints, default="1,31,32,96")
    p.add_argument("--prompt-len", type=int, default=12)
    p.add_argument("--decode-len", type=int, default=64)
    p.add_argument("--extra-prefill", type=csv_ints, default="512,1025,1344")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=7)
    args = p.parse_args()
    args.tasks = args.tasks.split(",")
    if not set(args.tasks) <= {"perf", "wiki", "gsm", "math", "coverage"}:
        p.error("Unknown task")
    if len(args.tasks) != len(set(args.tasks)):
        p.error("Duplicate task")
    if "coverage" not in args.tasks:
        args.tasks.append("coverage")
    if args.same_engine_control and not (args.variant == "port" and args.eager):
        p.error("Use --same-engine-control only on the eager candidate")
    if (
        min(args.min_m, args.warmup, args.repeats - 1, args.prompt_len, args.decode_len)
        < 1
    ):
        p.error("Invalid sizes")
    if args.max_m and args.max_m < args.min_m:
        p.error("Invalid coverage range")
    if (
        max(
            1025,
            *args.probe_sizes,
            *args.extra_prefill,
            max(args.batches) * args.prompt_len,
        )
        > args.max_batched
    ):
        p.error("One prefill must fit --max-batched")
    return args


def measure(args, llm, docs, rank, group, meta, tag, variant):
    root = args.results / tag
    root.mkdir(parents=True, exist_ok=True)
    if (root / f"rank{rank}.json").exists():
        raise FileExistsError(root)
    data = dict(meta, tag=tag, variant=variant)
    check, hashes = rpc(llm, "ra_inventory", rank == 0)
    data["kernel_check"] = check
    if rank == 0:
        write_json(root / "weights.json", hashes)
        print("LOADED", tag, data["init_sec"], check["kernels"], flush=True)
    write_json(root / f"load{rank}.json", data)
    for task in args.tasks:
        if task == "perf":
            data["throughput"] = timed(llm, docs, rank, group, args)
            if args.extra_prefill:
                data["prefill"] = timed(llm, docs, rank, group, args, True)
        elif task == "wiki":
            data["quality"] = score_windows(llm, docs, rank, group, root)
        elif task == "coverage":
            report = check_handoff(
                llm, docs, rank, group, args, root, variant == "port"
            )
            data["coverage_sha256"] = digest(report)
        else:
            run_generation(llm, task, rank, group, root)
        write_json(root / f"progress{rank}.json", data)
    data["peak_run_mib"] = torch.cuda.max_memory_allocated() / 2**20
    write_json(root / f"rank{rank}.json", data)
    dist.barrier(group=group)
    if rank == 0:
        print("COMPLETE", tag, flush=True)


def main():
    args = parse_args()
    rank = int(os.environ["RANK"])
    assert int(os.environ["WORLD_SIZE"]) == torch.cuda.device_count() == WORLD
    assert WORLD in (4, 8)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if args.variant == "port" and os.getenv("WOA_LIB"):
        torch.ops.load_library(os.environ["WOA_LIB"])
        assert hasattr(torch.ops._C, "sm90_wo_a_fp8_out")
    import vllm
    from vllm.distributed import get_dp_group

    assert Path(vllm.__file__).resolve().parents[1].name == args.variant
    docs = load_inputs(Path("inputs.jsonl"), 256)
    assert len(docs) == 256 and all(len(d) == 1025 for d in docs)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    llm = build(args)
    torch.cuda.synchronize()
    init = time.perf_counter() - start
    group = get_dp_group().cpu_group
    assert llm.llm_engine.external_launcher_dp
    assert dist.get_rank(group) == rank and dist.get_world_size(group) == WORLD
    v = sys.version_info
    clock_ok = (v[:2] == (3, 13) and v.micro >= 13) or v[:3] >= (3, 14, 4)
    meta = {
        "rank": rank,
        "scope": args.scope,
        "init_sec": init,
        "peak_init_mib": torch.cuda.max_memory_allocated() / 2**20,
        "python": platform.python_version(),
        "eligible_python": clock_ok,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "tasks": args.tasks,
        "checks": {"min_m": args.min_m, "max_m": args.max_m},
        "settings": {
            "protocol": PROTOCOL,
            "world": WORLD,
            "inputs": 256,
            "eager": args.eager,
            "seed": 42,
            "datasets": DIGEST,
            "wiki_sha256": digest(docs),
            "targets": PATTERN,
            "model_config_sha256": hashlib.sha256(
                (Path(args.model) / "config.json").read_bytes()
            ).hexdigest(),
            "capture_sizes": list(
                llm.llm_engine.vllm_config.compilation_config.decode_cudagraph_capture_request_sizes
                or []
            ),
            "batches": args.batches,
            "prompt_len": args.prompt_len,
            "decode_len": args.decode_len,
            "extra_prefill": args.extra_prefill,
            "max_batched": args.max_batched,
            "cpu_offload_gb": args.cpu_offload_gb,
            "kv_mib": args.kv_mib,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "probe_sizes": args.probe_sizes,
        },
    }
    measure(args, llm, docs, rank, group, meta, args.tag, args.variant)
    if args.same_engine_control:
        assert rpc(llm, "ra_fallback", True) == COUNT
        try:
            measure(
                args, llm, docs, rank, group, meta, args.same_engine_control, "control"
            )
        finally:
            rpc(llm, "ra_fallback", False)


if __name__ == "__main__":
    main()
