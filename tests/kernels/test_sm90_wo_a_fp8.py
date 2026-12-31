# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 grouped output projection with a K128 quantizing epilogue."""

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import fp8_einsum, is_deep_gemm_supported

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(90)
    or not is_deep_gemm_supported(),
    reason="Requires Hopper and the DeepGEMM reference",
)


@pytest.mark.parametrize("m", [32, 35, 128, 129, 512, 1025])
@torch.inference_mode()
def test_grouped_wo_a_matches_bf16_then_k128(m: int) -> None:
    """Check both tiles, a partial tile, TMA padding and BF16 rounding."""
    torch.manual_seed(17)
    dtype = torch.float8_e4m3fn
    pitch = (m + 3) // 4 * 4
    with torch.device("cuda"):
        a = (torch.randn(8, m, 4096) * 48).to(dtype).transpose(0, 1)
        a[0].zero_()
        b = (torch.randn(8, 1024, 4096) * 48).to(dtype)
        sa = torch.exp2(torch.randint(-9, -2, (8, 32, pitch)).float())
        sa = sa.permute(2, 0, 1)[:m]
        sb = torch.exp2(torch.randint(-12, -5, (8, 8, 32)).float())
        z = torch.empty((m, 8, 1024), dtype=torch.bfloat16)
        q = torch.empty((m, 8192), dtype=dtype)
        s = torch.empty_strided((m, 64), (1, pitch), dtype=torch.float32)

    fp8_einsum("bhr,hdr->bhd", (a, sa), (b, sb), z, recipe=(1, 128, 128))
    expected, scales = per_token_group_quant_fp8(
        z.flatten(1),
        128,
        column_major_scales=True,
        tma_aligned_scales=True,
        use_ue8m0=True,
    )
    torch.ops._C.sm90_wo_a_fp8_out(a, sa, b, sb, q, s)
    assert s.stride() == scales.stride()
    assert torch.equal(s, scales)
    assert torch.equal(q.view(torch.uint8), expected.view(torch.uint8))

    if m == 35:
        with pytest.raises(RuntimeError, match="TMA output scales"):
            torch.ops._C.sm90_wo_a_fp8_out(a, sa, b, sb, q, s.contiguous())


@torch.inference_mode()
def test_sm90_wo_b_consumes_only_tma_scales(dist_init, workspace_init):
    """A 35-row input distinguishes aligned scales from ordinary K128."""
    import vllm.envs as envs
    from tests.config_utils import create_test_vllm_config
    from vllm.config import CompilationConfig, set_current_vllm_config
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
        get_input_quant_key,
    )
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        ScaleLayout,
        kFp8Dynamic128Sym,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    cfg = create_test_vllm_config(
        model_config_kwargs={"dtype": "bfloat16"},
        compilation_config=CompilationConfig(mode=0),
    )
    cfg.kernel_config.linear_backend = "deep_gemm"
    config = OnlineQuantizationConfig(QuantizationConfigArgs(linear="fp8_per_block"))
    with (
        set_current_vllm_config(cfg),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        layer = RowParallelLinear(
            256, 256, bias=False, return_bias=False, quant_config=config
        )
        layer.weight.weight_loader(layer.weight, torch.ones((256, 256)))
        layout = ScaleLayout.COLUMN_MAJOR_TMA
        assert get_input_quant_key(layer) is None
        key = get_input_quant_key(layer, layout)
        x = torch.exp2((torch.arange(70) % 5).float()).bfloat16()
        x = x.view(35, 2).repeat_interleave(128, dim=1)
        if not (
            envs.VLLM_USE_DEEP_GEMM_E8M0 and envs.VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES
        ):
            assert key is None
            assert torch.isfinite(layer(x)).all()
            return
        assert key == kFp8Dynamic128Sym
        q, s = per_token_group_quant_fp8(
            x, 128, column_major_scales=True, tma_aligned_scales=True, use_ue8m0=True
        )
        assert torch.equal(
            layer(QuantizedActivation(q, s, x.dtype, x.shape, key, layout)), layer(x)
        )
        with pytest.raises(ValueError, match="TMA-aligned"):
            layer(QuantizedActivation(q, s.contiguous(), x.dtype, x.shape, key, layout))
