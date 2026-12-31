# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSV4.1 output projection with fused WO-A on Hopper and Blackwell."""

from collections.abc import Callable

import torch
from torch import nn

from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
    FlashInferCutedslMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.pytorch import TorchMxFp8LinearKernel
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    ScaleLayout,
    kFp8Dynamic128Sym,
    kMxfp8Dynamic,
)
from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import (
    fused_inv_rope_fp8_quant,
)
from vllm.platforms import current_platform


def _fused_wo_a_max_tokens(layer: nn.Module) -> int:
    max_tokens = getattr(layer, "_fused_wo_a_token_limit", None)
    if max_tokens is None:
        # Additional token tiles only pay off for smaller grids.
        ctas_per_tile = layer.n_local_heads * (layer.o_lora_rank // 128)
        max_tokens = 96 if ctas_per_tile <= 128 else 32
        layer._fused_wo_a_token_limit = max_tokens
    return max_tokens


def _can_fuse_wo_a(layer: nn.Module) -> bool:
    """Whether the attention layer matches the fused WO-A kernel's layout."""
    # The fused kernel never materializes the BF16 input an adapter on wo_a
    # needs, so such a layer takes ``deep_gemm_fp8_o_proj`` instead.
    if getattr(layer.wo_a, "requires_unquantized_input", False):
        return False
    method = getattr(layer.wo_b, "scheme", layer.wo_b.quant_method)
    return (
        current_platform.is_device_capability_family(100)
        # WO-A is FP8 with per-32 scales, and WO-B takes MXFP8 input directly.
        and layer._einsum_recipe == (1, 1, 32)
        and get_input_quant_key(layer.wo_b) == kMxfp8Dynamic
        and isinstance(
            getattr(method, "kernel", None),
            (FlashInferCutedslMxfp8LinearKernel, TorchMxFp8LinearKernel),
        )
        # A group's heads form one portable (<= 8 CTA) cluster.
        and layer.n_local_heads // layer.n_local_groups <= 8
        and (layer.nope_head_dim, layer.rope_head_dim) == (448, 64)
        and layer.o_lora_rank % 128 == 0
    )


def _fused_wo_a_shape(layer: nn.Module) -> dict[str, int]:
    """The fused WO-A kernel's warmup arguments for `layer`."""
    return dict(
        max_tokens=_fused_wo_a_max_tokens(layer),
        n_groups=layer.n_local_groups,
        heads_per_group=layer.n_local_heads // layer.n_local_groups,
        o_lora_rank=layer.o_lora_rank,
    )


def precompile_dsv41_o_proj_early_trigger(layer: nn.Module, max_tokens: int) -> None:
    """Compile the fused WO-A variant `dsv41_o_proj` dispatches with
    `early_trigger`, for its token counts up to `max_tokens`."""
    if _can_fuse_wo_a(layer):
        from .fused_wo_a import _FUSED_WO_A_KERNEL

        shape = _fused_wo_a_shape(layer)
        shape["max_tokens"] = min(shape["max_tokens"], max_tokens)
        _FUSED_WO_A_KERNEL.warmup(**shape, early_trigger=True)


def register_dsv41_o_proj_warmup(layer: nn.Module) -> None:
    """Warm the fused WO-A token counts `dsv41_o_proj` can dispatch."""
    # Draft models load outside the warmup registry; their layers share the
    # target's attention shapes, so the target's registration covers them too.
    if _can_fuse_wo_a(layer):
        from .fused_wo_a import _FUSED_WO_A_KERNEL

        _FUSED_WO_A_KERNEL.register_warmup(**_fused_wo_a_shape(layer))


def _can_fuse_sm90_wo_a(layer: nn.Module) -> bool:
    # The pre-quantized path does not materialize either BF16 adapter input.
    return (
        layer.n_local_groups == 8
        and layer.n_local_heads == 64
        and layer.o_lora_rank == 1024
        and (layer.nope_head_dim, layer.rope_head_dim) == (448, 64)
        and layer.gemm_rs is None
        and not getattr(layer.wo_a, "requires_unquantized_input", False)
        and layer.wo_a.tp_size == 1
        and layer._einsum_recipe == (1, 128, 128)
        and layer.wo_a.weight.dtype == torch.float8_e4m3fn
        and layer.wo_a.weight.shape == (8, 1024, 4096)
        and layer.wo_a.weight.is_contiguous()
        and getattr(layer.wo_a, "weight_scale_inv", None) is not None
        and layer.wo_a.weight_scale_inv.shape == (8, 8, 32)
        and layer.wo_a.weight_scale_inv.dtype == torch.float32
        and get_input_quant_key(layer.wo_b, ScaleLayout.COLUMN_MAJOR_TMA)
        == kFp8Dynamic128Sym
        and hasattr(torch.ops._C, "sm90_wo_a_fp8_out")
    )


def _sm90_wo_a(
    layer: nn.Module, o: torch.Tensor, positions: torch.Tensor
) -> QuantizedActivation:
    a, sa = fused_inv_rope_fp8_quant(
        o,
        positions,
        layer.rotary_emb.cos_sin_cache,
        n_groups=8,
        heads_per_group=8,
        nope_dim=448,
        rope_dim=64,
        quant_group_size=128,
        tma_aligned_scales=False,
    )
    m = a.shape[0]
    q = a.new_empty((m, 8192))
    s = sa.new_empty((64, (m + 3) // 4 * 4)).T[:m]
    torch.ops._C.sm90_wo_a_fp8_out(
        a, sa, layer.wo_a.weight, layer.wo_a.weight_scale_inv, q, s
    )
    return QuantizedActivation(
        q, s, o.dtype, q.shape, kFp8Dynamic128Sym, ScaleLayout.COLUMN_MAJOR_TMA
    )


def dsv41_o_proj(
    layer: nn.Module,
    attn_out: torch.Tensor,
    positions: torch.Tensor,
    wo_b_proj: Callable[..., torch.Tensor] | None = None,
    early_trigger: bool = False,
) -> torch.Tensor:
    """`deep_gemm_fp8_o_proj` with WO-A fused for small SM100/SM103 batches;
    `wo_b_proj` replaces `layer._wo_b_proj`. With `early_trigger`, the
    fused WO-A launches `wo_b_proj` (PDL) right after its TMEM allocation,
    for a `wo_b_proj` that loads its weights before its grid wait."""
    o = attn_out[:, : layer.n_local_heads, :]
    # Keep FlashInfer swapAB for small M and DeepGEMM for large prefills.
    if (
        wo_b_proj is None
        and 32 <= o.shape[0] <= 2048
        and current_platform.is_device_capability_family(90)
        and _can_fuse_sm90_wo_a(layer)
    ):
        return layer._wo_b_proj(_sm90_wo_a(layer, o, positions))
    wo_b_proj = wo_b_proj or layer._wo_b_proj
    cos_sin_cache = layer.rotary_emb.cos_sin_cache
    if 1 <= o.shape[0] <= _fused_wo_a_max_tokens(layer) and _can_fuse_wo_a(layer):
        from .fused_wo_a import _FUSED_WO_A_KERNEL

        q, scales = _FUSED_WO_A_KERNEL(
            x=o,
            positions=positions,
            rope=cos_sin_cache,
            weight=layer.wo_a.weight,
            weight_scale=layer.wo_a.weight_scale,
            early_trigger=early_trigger,
        )
        return wo_b_proj(
            QuantizedActivation(q, scales, o.dtype, q.shape, kMxfp8Dynamic)
        )
    z = layer.wo_a.grouped_forward(
        o,
        positions,
        cos_sin_cache,
        n_groups=layer.n_local_groups,
        heads_per_group=layer.n_local_heads // layer.n_local_groups,
        nope_dim=layer.nope_head_dim,
        rope_dim=layer.rope_head_dim,
        o_lora_rank=layer.o_lora_rank,
        einsum_recipe=layer._einsum_recipe,
        tma_aligned_scales=layer._tma_aligned_scales,
    )
    return wo_b_proj(z.flatten(1))
