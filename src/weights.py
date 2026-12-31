"""Compare every real pair and a graph replay at the tile boundaries."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from loader import (
    cleanup_dist_env_and_memory,
    create_test_vllm_config,
    init_distributed_environment,
    init_workspace_manager,
    initialize_model_parallel,
    set_current_vllm_config,
    set_default_torch_dtype,
)
from projection import Projection, graph
from vllm.config import CompilationConfig
from vllm.models.deepseek_v41.nvidia.ops.o_proj import dsv41_o_proj
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)


@torch.inference_mode()
def main():
    root = Path("/model")
    if os.getenv("WOA_LIB"):
        torch.ops.load_library(os.environ["WOA_LIB"])
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    torch.manual_seed(32)
    torch.cuda.set_device(0)
    cfg = create_test_vllm_config(
        model_config_kwargs={"dtype": "bfloat16"},
        compilation_config=CompilationConfig(mode=0),
    )
    cfg.kernel_config.linear_backend_per_quant = {"fp8_block_w8a8": "deep_gemm"}
    all_rows = {}
    with TemporaryDirectory() as tmp, set_current_vllm_config(cfg):
        init_distributed_environment(1, 0, (Path(tmp) / "init").as_uri(), 0, "nccl")
        initialize_model_parallel(1, 1)
        init_workspace_manager(torch.device("cuda:0"))
        with (
            torch.cuda.stream(torch.cuda.Stream()),
            torch.device("cuda"),
            set_default_torch_dtype(torch.bfloat16),
        ):
            for i in range(40):
                l = Projection(i, root, index)
                results = {}
                for m in (31, 32, 35, 96, 128, 129, 256, 512, 1025, 1344, 2048, 2049):
                    x = torch.randn(m, 64, 512)
                    pos = torch.arange(m)
                    seen = []
                    h = l.wo_b.register_forward_pre_hook(
                        lambda _, args: seen.append(args[0])
                    )

                    def run():
                        return dsv41_o_proj(l, x, pos)

                    a = dsv41_o_proj(l, x, pos, wo_b_proj=l._wo_b_proj)
                    b = run()
                    h.remove()
                    active = 32 <= m <= 2048
                    assert isinstance(seen[1], QuantizedActivation) == active
                    rec = dict(
                        fused=active,
                        output_diff=(a != b).sum().item(),
                        output_values=a.numel(),
                    )
                    if active:
                        q, s = per_token_group_quant_fp8(
                            seen[0],
                            128,
                            column_major_scales=True,
                            tma_aligned_scales=True,
                            use_ue8m0=True,
                        )
                        qa = seen[1]
                        rec.update(
                            codes=q.numel(),
                            scales=s.numel(),
                            code_diff=(qa.data.view(torch.uint8) != q.view(torch.uint8))
                            .sum()
                            .item(),
                            scale_diff=(qa.scale != s).sum().item(),
                        )
                    if m in (35, 129):
                        g, y = graph(run)
                        g.replay()
                        rec.update(replay_equal=torch.equal(y, a))
                        del g, y
                    results[m] = rec
                all_rows[i] = results
                print(
                    "LAYER",
                    i,
                    sum(v["output_diff"] for v in results.values()),
                    sum(v.get("code_diff", 0) for v in results.values()),
                    flush=True,
                )
                Path("results/weights.json").write_text(json.dumps(all_rows))
                del l
        cleanup_dist_env_and_memory()


if __name__ == "__main__":
    main()
