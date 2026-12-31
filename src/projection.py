"""Real grouped wo_a / wo_b with the unmodified online loader, graph replay ABBA."""

import argparse
import json
import math
import os
import platform
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import vllm
from loader import (
    load,
    create_test_vllm_config,
    set_current_vllm_config,
    set_default_torch_dtype,
    init_distributed_environment,
    initialize_model_parallel,
    cleanup_dist_env_and_memory,
    init_workspace_manager,
)
from vllm.models.deepseek_v41.nvidia.ops.o_proj import dsv41_o_proj, _sm90_wo_a
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)


def graph(f):
    for _ in range(6):
        eager = f()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        y = f()
    g.replay()
    assert torch.equal(y, eager)
    return g, y


def timing(funcs, flush, n):
    pairs = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(4 * n)
    ]
    order = [0, 1, 1, 0] * n
    graphs = [graph(fn) for fn in funcs]
    for _ in range(20):
        for g, _ in graphs:
            g.replay()
    for idx, (a, b) in zip(order, pairs, strict=True):
        flush.zero_()
        a.record()
        graphs[idx][0].replay()
        b.record()
    torch.cuda.synchronize()
    dt = [[], []]
    for idx, (a, b) in zip(order, pairs, strict=True):
        dt[idx].append(1000 * a.elapsed_time(b))
    base, cand = [x for _, x in graphs]
    diff = cand.float() - base.float()
    med = list(map(statistics.median, dt))
    return dict(
        median_us=med,
        change_pct=(med[1] / med[0] - 1) * 100,
        us=dt,
        output_diff=int((diff != 0).sum().item()),
        rel_l2=(diff.norm() / base.float().norm().clamp_min(1e-7)).item(),
    )


class Projection(torch.nn.Module):
    def __init__(self, layer, model, index):
        super().__init__()
        self.wo_a = load(layer, "attn.wo_a", model, index)[0]
        self.wo_b = load(layer, "attn.wo_b", model, index)[0]
        self.gemm_rs = None
        self.n_local_groups = 8
        self.n_local_heads = 64
        self.nope_head_dim = 448
        self.rope_head_dim = 64
        self.o_lora_rank = 1024
        self._einsum_recipe = (1, 128, 128)
        self._tma_aligned_scales = False
        self.rotary_emb = torch.nn.Module()
        x = torch.randn(8192, 32, dtype=torch.float32)
        self.rotary_emb.cos_sin_cache = torch.cat([x.cos(), x.sin()], dim=-1)

    def _wo_b_proj(self, z):
        return self.wo_b(z)


def measure(l, m, flush, rounds, lower, upper):
    x = torch.randn(m, 64, 512)
    pos = torch.arange(m)

    def ref():
        return dsv41_o_proj(l, x, pos, wo_b_proj=l._wo_b_proj)

    def target():
        return dsv41_o_proj(l, x, pos)

    seen = []
    h = l.wo_b.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    a = ref()
    b = target()
    h.remove()
    expected = lower <= m <= upper
    assert isinstance(seen[0], torch.Tensor)
    assert isinstance(seen[1], QuantizedActivation) == expected, (m, type(seen[1]))
    qa = seen[1] if expected else _sm90_wo_a(l, x, pos)
    code, scale = per_token_group_quant_fp8(
        seen[0], 128, column_major_scales=True, tma_aligned_scales=True, use_ue8m0=True
    )
    assert qa.scale.stride() == scale.stride()
    r = dict(
        rows=m,
        fused=expected,
        code_diff=(qa.data.view(torch.uint8) != code.view(torch.uint8)).sum().item(),
        scale_diff=(qa.scale != scale).sum().item(),
    )
    r.update(timing([ref, target], flush, rounds))
    assert math.isfinite(r["rel_l2"])
    print(
        "ROW",
        m,
        expected,
        r["code_diff"],
        r["scale_diff"],
        r["output_diff"],
        round(r["rel_l2"], 7),
        *[round(k, 3) for k in (*r["median_us"], r["change_pct"])],
        flush=True,
    )
    return r


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("/model"))
    p.add_argument(
        "--rows",
        default="1,31,32,35,64,96,128,129,192,256,384,512,768,960,1024,1025,1344,2048,4096",
    )
    p.add_argument("--layers", default="0,19,39")
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--lower", type=int, default=32)
    p.add_argument("--upper", type=int, default=99999)
    p.add_argument("--backend", default="deep_gemm")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if os.getenv("WOA_LIB"):
        torch.ops.load_library(os.environ["WOA_LIB"])
    idx = json.loads((a.model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    torch.cuda.set_device(0)
    torch.manual_seed(708)
    from vllm.config import CompilationConfig

    cfg = create_test_vllm_config(
        model_config_kwargs={"dtype": "bfloat16"},
        compilation_config=CompilationConfig(mode=0),
    )
    cfg.kernel_config.linear_backend_per_quant = {"fp8_block_w8a8": a.backend}
    report = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
        backend=a.backend,
        rounds=a.rounds,
        layers={},
    )
    with TemporaryDirectory() as tmp, set_current_vllm_config(cfg):
        init_distributed_environment(1, 0, (Path(tmp) / "init").as_uri(), 0, "nccl")
        initialize_model_parallel(1, 1)
        init_workspace_manager(torch.device("cuda:0"))
        with (
            torch.cuda.stream(torch.cuda.Stream()),
            torch.device("cuda"),
            set_default_torch_dtype(torch.bfloat16),
        ):
            flush = torch.empty(160 * 2**20, dtype=torch.uint8)
            for i in map(int, a.layers.split(",")):
                l = Projection(i, a.model, idx)
                kernel = type(l.wo_b.quant_method.fp8_linear).__name__
                engine = l.wo_b.quant_method.fp8_linear
                print(
                    "QUANT",
                    cfg.compilation_config.custom_ops,
                    getattr(engine, "fallback", engine).quant_fp8._forward_method,
                    engine.input_quant_key(),
                    flush=True,
                )
                print(
                    "LAYER",
                    i,
                    kernel,
                    l.wo_a.weight.shape,
                    l.wo_a.weight.stride(),
                    l.wo_a.weight_scale_inv.stride(),
                    flush=True,
                )
                report["layers"][i] = dict(
                    kernel=kernel,
                    measurements=[
                        measure(l, m, flush, a.rounds, a.lower, a.upper)
                        for m in map(int, a.rows.split(","))
                    ],
                )
                a.out.write_text(json.dumps(report, allow_nan=False))
                del l
        cleanup_dist_env_and_memory()


if __name__ == "__main__":
    main()
