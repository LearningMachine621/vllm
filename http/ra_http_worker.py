"""Worker-local registration and one-shot verification for the HTTP benchmark."""

import json
import os
from pathlib import Path


def register(variant):
    import torch
    import vllm
    from vllm.models.deepseek_v41.nvidia.ops import o_proj

    if Path(vllm.__file__).resolve().parents[1].name != variant:
        raise RuntimeError(f"Wrong checkout for {variant}: {vllm.__file__}")
    if variant == "port":
        # The normal packaged build registers this op in vllm._C. The test
        # image runs the PR's three CUDA sources as a stable ABI extension.
        if not hasattr(torch.ops._C, "sm90_wo_a_fp8_out"):
            torch.ops.load_library("/study/woa_stable.so")
        if not hasattr(torch.ops._C, "sm90_wo_a_fp8_out"):
            raise RuntimeError("The candidate did not register the CUDA op")
        if not callable(getattr(o_proj, "_sm90_wo_a", None)):
            raise RuntimeError("Expected the SM90 fused projection path")
    elif variant != "base" or hasattr(torch.ops._C, "sm90_wo_a_fp8_out"):
        raise RuntimeError("Reference worker must use the unmodified library")
    return o_proj


class OutputProbe:
    def init_worker_extension(self):
        import torch

        variant = os.environ["RA_HTTP_VARIANT"]
        path = Path(os.environ["RA_HTTP_DIR"])
        rank = self.vllm_config.parallel_config.data_parallel_rank
        op = register(variant)
        meta = {
            "variant": variant,
            "rank": rank,
            "kernel_registered": variant == "port",
        }
        (path / f"worker{rank}.json").write_text(json.dumps(meta))
        if variant == "base":
            return
        original = op._sm90_wo_a
        captured = False
        same_inputs = {}

        def observe(*args, **kwargs):
            nonlocal captured
            qa = original(*args, **kwargs)
            m, k = qa.data.shape
            assert k == 8192 and qa.data.dtype == torch.float8_e4m3fn
            assert qa.scale.shape == (m, 64) and qa.scale.dtype == torch.float32
            assert qa.scale.stride() == (1, ((m + 3) // 4) * 4)
            if torch.cuda.is_current_stream_capturing():
                if not captured:
                    captured = True
                    (path / f"capture{rank}.json").write_text(
                        json.dumps(dict(meta, m=m, k=k))
                    )
            elif (path / "probe.ready").is_file():
                from vllm.model_executor.layers.quantization.utils.fp8_utils import (
                    per_token_group_quant_fp8,
                )

                # Shadow comparison on actual attention activations before timing.
                layer, o, pos = args
                z = layer.wo_a.grouped_forward(
                    o,
                    pos,
                    layer.rotary_emb.cos_sin_cache,
                    n_groups=8,
                    heads_per_group=8,
                    nope_dim=448,
                    rope_dim=64,
                    o_lora_rank=1024,
                    einsum_recipe=layer._einsum_recipe,
                    tma_aligned_scales=False,
                )
                q, s = per_token_group_quant_fp8(
                    z.flatten(1),
                    128,
                    column_major_scales=True,
                    tma_aligned_scales=True,
                    use_ue8m0=True,
                )
                same_inputs[layer.wo_a.prefix] = {
                    "m": m,
                    "elements": q.numel(),
                    "scales": s.numel(),
                    "code_diff": (qa.data.view(torch.uint8) != q.view(torch.uint8))
                    .sum()
                    .item(),
                    "scale_diff": (qa.scale != s).sum().item(),
                }
                if len(same_inputs) == 40:
                    op._sm90_wo_a = original
                    record = dict(
                        meta, m=m, k=k, stride=qa.scale.stride(), layers=same_inputs
                    )
                    (path / f"handoff{rank}.json").write_text(json.dumps(record))
                    print("RA_HTTP_HANDOFF", rank, len(same_inputs), flush=True)
            return qa

        op._sm90_wo_a = observe
