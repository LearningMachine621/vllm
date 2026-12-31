"""Check actual DSv4.1 checkpoint loaders, schedules and matmuls on a single H100."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from tests.config_utils import create_test_vllm_config
from vllm.config import set_current_vllm_config
from vllm.config.quantization import QuantizationConfigArgs
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PerBlockOnlineLinearMethod,
)
from vllm.models.deepseek_v4.common.grouped_wo_a import DeepseekV4GroupedWoA
from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config
from vllm.utils.deep_gemm import (
    fp8_einsum,
    is_deep_gemm_e8m0_used,
)
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.workspace import init_workspace_manager

FAMILIES = {
    "attn.wo_b": ("attn.wo_b",),
    "attn.wo_a": ("attn.wo_a",),
    "attn.wq_b": ("attn.wq_b",),
    "attn.fused_wqa_wkv": ("attn.wq_a", "attn.wkv"),
    "attn.indexer.wq_b": ("attn.indexer.wq_b",),
    "engram.wkv": ("engram.wkv",),
}


def independent(raw, scales, power2):
    n, k = raw.shape
    src = raw.float().view(n // 32, 32, k // 32, 32)
    scale = torch.exp2(scales.view(torch.uint8).float() - 127)
    w = (src * scale[:, None, :, None]).reshape(n, k)
    chunks = w.view(n // 128, 128, k // 128, 128)
    target = chunks.abs().amax((1, 3)).clamp_min(1e-4) / 448
    if power2:
        target = torch.exp2(torch.ceil(torch.log2(target)))
    inv = target.reciprocal()[:, None, :, None]
    codes = (chunks * inv).to(torch.float8_e4m3fn).view(n, k)
    return w.bfloat16(), codes, target


def load(layer_id, name, root, index):
    def fetch(key):
        with safe_open(root / index[key], framework="pt", device="cpu") as handle:
            return handle.get_tensor(key).cuda()

    pairs = [
        tuple(
            fetch(f"layers.{layer_id}.{stem}.{suffix}")
            for suffix in ("weight", "scale")
        )
        for stem in FAMILIES[name]
    ]
    raw, scales = [torch.cat(seq, dim=0) for seq in zip(*pairs, strict=True)]
    n, k = raw.shape
    cfg = DeepseekV4FP8Config(weight_block_size=[32, 32])
    prefix = f"model.layers.{layer_id}.{name}"
    cfg.online_quantization_config = OnlineQuantizationConfig(
        QuantizationConfigArgs(targets={prefix: "fp8_per_block"})
    )
    opts = {"bias": False, "prefix": prefix, "quant_config": cfg, "return_bias": False}
    if name == "attn.wo_a":
        layer = DeepseekV4GroupedWoA(k, n, n_groups=8, **opts)
        layer.is_bmm = True
        layer.bmm_batch_size = 8
    elif name == "attn.wo_b":
        layer = RowParallelLinear(k, n, **opts)
    elif len(pairs) > 1:
        layer = MergedColumnParallelLinear(k, [p[0].shape[0] for p in pairs], **opts)
    else:
        layer = ColumnParallelLinear(k, n, **opts)
    assert isinstance(layer.quant_method, Fp8PerBlockOnlineLinearMethod)
    for i, (w, s) in enumerate(pairs):
        args = (i,) if len(pairs) > 1 else ()
        layer.weight.weight_loader(layer.weight, w, *args)
        layer.weight_scale.weight_loader(layer.weight_scale, s, *args)
    layer.quant_method.process_weights_after_loading(layer)
    assert not hasattr(layer, "weight_scale")
    assert not layer.quant_method.requantization_source_parameters
    return layer, raw, scales


def measure(layer, raw, scales, m_list):
    n, k = raw.shape
    weight, codes, sf = independent(raw, scales, is_deep_gemm_e8m0_used())
    q = layer.weight
    s = layer.weight_scale_inv
    grouped = bool(getattr(layer, "is_bmm", False))
    assert list(q.shape) == ([8, n // 8, k] if grouped else [n, k])
    assert list(s.shape) == ([8, n // 1024, k // 128] if grouped else list(sf.shape))
    assert q.dtype == torch.float8_e4m3fn and s.dtype == torch.float32
    report = {
        "kernel": type(layer.quant_method.fp8_linear).__name__,
        "shape": list(q.shape),
        "scale_shape": list(s.shape),
        "code_diff": (q.reshape(n, k).view(torch.uint8) != codes.view(torch.uint8))
        .sum()
        .item(),
        "scale_diff": (s.reshape_as(sf) != sf).sum().item(),
        "elements": n * k,
        "output_vs_bf16": {},
    }
    for m in m_list:
        if grouped:
            x = torch.randn((m, 8, k))
            ref = torch.bmm(
                x.transpose(0, 1), weight.view(8, n // 8, k).transpose(1, 2)
            ).transpose(0, 1)
            t = x.float().view(m, 8, k // 128, 128)
            sx = torch.exp2(
                torch.ceil(torch.log2(t.abs().amax(-1).clamp_min(1e-4) / 448))
            )
            a = (t / sx[..., None]).to(torch.float8_e4m3fn).view_as(x)
            sf_a = torch.empty(
                (8, k // 128, (m + 3) // 4 * 4), dtype=torch.float32
            ).permute(2, 0, 1)[:m]
            sf_a.copy_(sx)
            out = torch.empty((m, 8, n // 8))
            fp8_einsum("bhr,hdr->bhd", (a, sf_a), (q, s), out, recipe=(1, 128, 128))
        else:
            x = torch.randn((m, k))
            ref = x @ weight.T
            out = layer(x)
        assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
        report["output_vs_bf16"][m] = (
            (out.float() - ref.float()).norm() / ref.float().norm()
        ).item()
    return report


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("/model"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--all", action="store_true")
    p.add_argument("--backend", default="auto")
    p.add_argument("--expect", choices=["single", "twice"], default="single")
    p.add_argument("--rows", default="1,31,32,96,512")
    a = p.parse_args()
    idx = json.loads((a.model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    config = create_test_vllm_config(model_config_kwargs={"dtype": "bfloat16"})
    config.kernel_config.linear_backend = a.backend
    torch.cuda.set_device(0)
    torch.manual_seed(20261229)
    stats = {}
    with TemporaryDirectory() as tmp, set_current_vllm_config(config):
        init_distributed_environment(1, 0, (Path(tmp) / "init").as_uri(), 0, "nccl")
        initialize_model_parallel(1, 1)
        init_workspace_manager(torch.device("cuda:0"))
        with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
            for name, stems in FAMILIES.items():
                ids = [i for i in range(40) if f"layers.{i}.{stems[0]}.weight" in idx]
                assert ids, name
                for i in ids if a.all else ids[:1]:
                    layer, w, s = load(i, name, a.model, idx)
                    rows = list(map(int, a.rows.split(","))) if i == ids[0] else []
                    stats[f"{i}.{name}"] = measure(layer, w, s, rows)
                    if rows:
                        print(name, stats[f"{i}.{name}"], flush=True)
                    del layer, w, s
        cleanup_dist_env_and_memory()
    summary = {
        "ue8m0": is_deep_gemm_e8m0_used(),
        "kernels": Counter(x["kernel"] for x in stats.values()),
        "layers": len(stats),
        **{
            k: sum(x[k] for x in stats.values())
            for k in ("code_diff", "scale_diff", "elements")
        },
    }
    a.output.write_text(
        json.dumps({"summary": summary, "layers": stats}, indent=2, allow_nan=False)
    )
    print("SUMMARY", summary)
    assert len(stats) == (170 if a.all else 6)
    if a.expect == "single":
        assert summary["code_diff"] == summary["scale_diff"] == 0
    else:
        assert summary["code_diff"] > 0


if __name__ == "__main__":
    main()
