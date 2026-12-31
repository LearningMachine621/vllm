"""Check the production gates and require an actual handoff in the positive case."""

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
from projection import Projection
from vllm.config import CompilationConfig
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.models.deepseek_v41.nvidia.ops.o_proj import dsv41_o_proj


@torch.inference_mode()
def main():
    root = Path("/model")
    if os.getenv("WOA_LIB"):
        torch.ops.load_library(os.environ["WOA_LIB"])
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    torch.cuda.set_device(0)
    torch.manual_seed(102)
    cfg = create_test_vllm_config(
        model_config_kwargs={"dtype": "bfloat16"},
        compilation_config=CompilationConfig(mode=0),
    )
    cfg.kernel_config.linear_backend_per_quant = {"fp8_block_w8a8": "auto"}
    record = {}
    with TemporaryDirectory() as tmp, set_current_vllm_config(cfg):
        init_distributed_environment(1, 0, (Path(tmp) / "init").as_uri(), 0, "nccl")
        initialize_model_parallel(1, 1)
        init_workspace_manager(torch.device("cuda:0"))
        with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
            l = Projection(19, root, index)
            x = torch.randn(96, 64, 512)
            pos = torch.arange(96)
            calls = []
            h = l.wo_b.register_forward_pre_hook(
                lambda _, args: calls.append(isinstance(args[0], QuantizedActivation))
            )
            normal = dsv41_o_proj(l, x, pos, wo_b_proj=l._wo_b_proj)
            assert calls == [False]
            for target, attr in (
                (l.wo_a, "requires_unquantized_input"),
                (l.wo_b, "requires_unquantized_input"),
                (l, "gemm_rs"),
            ):
                old = getattr(target, attr)
                setattr(target, attr, True)
                guarded = dsv41_o_proj(l, x, pos)
                setattr(target, attr, old)
                assert torch.equal(guarded, normal) and not calls[-1]
            assert torch.equal(dsv41_o_proj(l, x, pos), normal)
            h.remove()
            assert calls == [False, False, False, False, True]
            record = {
                "kernel": type(l.wo_b.quant_method.fp8_linear).__name__,
                "fp8_used": dict(
                    zip(
                        [
                            "callback",
                            "wo_a_needs_bf16",
                            "wo_b_needs_bf16",
                            "gemm_rs_bound",
                            "eligible",
                        ],
                        calls,
                        strict=True,
                    )
                ),
            }
        cleanup_dist_env_and_memory()
    print(json.dumps(record), flush=True)
    Path("results/gates.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
