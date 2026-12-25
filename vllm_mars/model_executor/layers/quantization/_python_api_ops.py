# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

"""HCTLASS MoE expert filtering contract.

filter_expert=True handles -1 expert IDs in processed blocks. False requires
those blocks to have nonnegative expert IDs; otherwise the kernel can crash.
Unused -1 tail blocks beyond num_tokens_post_padded do not require filtering.
Alignment without an expert map, or with ignore_invalid_experts=True, leaves
only nonnegative expert IDs in processed blocks.
"""

from typing import Any

import torch
import contextlib
from vllm.utils.torch_utils import direct_register_custom_op, is_torch_equal_or_newer

# support W4A8 Per-Channel start
# Init FusedMoeGEMM instance
hctlass_moe_gemm = None
hctlass_scaled_gemm = None
with contextlib.suppress(ImportError):
    if hctlass_moe_gemm is None:
        from hctlassEx import FusedMoeGEMM

        hctlass_moe_gemm = FusedMoeGEMM()

    if hctlass_scaled_gemm is None:
        from hctlassEx import ScaledGEMM

        hctlass_scaled_gemm = ScaledGEMM()


# GEMM
def hctlassEx_fused_moe_w4a8_gemm_per_channel(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    EM: int,
    topk: int,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    b_bias: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    filter_expert: bool = True,
) -> torch.Tensor:
    assert hctlass_moe_gemm is not None, "hctlassMoeGEMM is not imported correctly"
    hctlass_moe_gemm(
        batch_size,
        N,
        K,
        num_experts,
        EM,
        topk,
        a,
        b,
        c,
        a_scales,
        b_scales,
        b_bias,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        filter_expert=filter_expert,
    )
    return c


# Fake
def hctlassEx_fused_moe_w4a8_gemm_per_channel_fake(
    batch_size,
    N,
    K,
    num_experts,
    EM,
    topk,
    a,
    b,
    c,
    a_scales,
    b_scales,
    b_bias,
    topk_weights,
    token_ids,
    expert_ids,
    num_tokens_post_padded,
    mul_routed_weight,
    filter_expert: bool = True,
) -> torch.Tensor:
    return c


direct_register_custom_op(
    op_name="hctlassEx_fused_moe_w4a8_gemm_per_channel",
    op_func=hctlassEx_fused_moe_w4a8_gemm_per_channel,
    mutates_args=["c"],
    fake_impl=hctlassEx_fused_moe_w4a8_gemm_per_channel_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


#  get Kernel M
def hctlassEx_fused_moe_w4a8_get_kernel_m_per_channel(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    topk: int,
) -> int:
    assert hctlass_moe_gemm is not None, "hctlassOp is not imported correctly"
    return hctlass_moe_gemm.get_kernel_m(a, b, c, num_experts, batch_size, N, K, topk)


# end


def hctlassEx_fused_moe_w4a16_get_kernel_m(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    topk: int,
    group_size: int,
) -> int:
    assert hctlass_moe_gemm is not None, "hctlass op is not imported correctly"
    return hctlass_moe_gemm.get_kernel_m(
        a,
        b,
        c,
        num_experts,
        batch_size,
        N,
        K,
        topk,
        is_blockwise=True,
        group_size=group_size,
    )


def hctlassEx_fused_moe_w4a16_gemm(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    EM: int,
    topk: int,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor | None,
    b_scales: torch.Tensor,
    b_bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    group_size: int,
    b_zp: torch.Tensor | None,
    filter_expert: bool = True,
) -> torch.Tensor:
    assert hctlass_moe_gemm is not None, "hctlass op is not imported correctly"
    hctlass_moe_gemm(
        batch_size,
        N,
        K,
        num_experts,
        EM,
        topk,
        a,
        b,
        c,
        a_scales,
        b_scales,
        b_bias,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        is_blockwise=True,
        group_size=group_size,
        zp_b=b_zp,
        filter_expert=filter_expert,
    )
    return c


def hctlassEx_fused_moe_w4a16_gemm_fake(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    EM: int,
    topk: int,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor | None,
    b_scales: torch.Tensor,
    b_bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    group_size: int,
    b_zp: torch.Tensor | None,
    filter_expert: bool = True,
) -> torch.Tensor:
    return c


direct_register_custom_op(
    op_name="hctlassEx_fused_moe_w4a16_gemm",
    op_func=hctlassEx_fused_moe_w4a16_gemm,
    mutates_args=["c"],
    fake_impl=hctlassEx_fused_moe_w4a16_gemm_fake,
    tags=(
        ()
        if is_torch_equal_or_newer("2.7.0")
        else (torch.Tag.needs_fixed_stride_order,)
    ),
)


def hctlassEx_fused_moe_bf16_get_kernel_m(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    topk: int,
) -> int:
    assert hctlass_moe_gemm is not None, "hctlass op is not imported correctly"
    kernel_m = hctlass_moe_gemm.get_kernel_m(
        A, B, C, num_experts, batch_size, N, K, topk
    )
    return kernel_m


def hctlassEx_fused_moe_bf16_gemm(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    EM: int,
    topk: int,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    scale_a: torch.Tensor | None,
    scale_b: torch.Tensor | None,
    bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    filter_expert: bool = True,
) -> torch.Tensor:
    assert hctlass_moe_gemm is not None, "hctlass op is not imported correctly"
    hctlass_moe_gemm(
        batch_size,
        N,
        K,
        num_experts,
        EM,
        topk,
        A,
        B,
        C,
        scale_a,
        scale_b,
        bias,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        filter_expert=filter_expert,
    )
    return C


def hctlassEx_fused_moe_bf16_gemm_fake(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    EM: int,
    topk: int,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    scale_a: torch.Tensor | None,
    scale_b: torch.Tensor | None,
    bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    filter_expert: bool = True,
) -> torch.Tensor:
    return C


direct_register_custom_op(
    op_name="hctlassEx_fused_moe_bf16_gemm",
    op_func=hctlassEx_fused_moe_bf16_gemm,
    mutates_args=["C"],
    fake_impl=hctlassEx_fused_moe_bf16_gemm_fake,
    tags=(
        ()
        if is_torch_equal_or_newer("2.7.0")
        else (torch.Tag.needs_fixed_stride_order,)
    ),
)


# w8a8 scaled mm
def hctlassEx_w8a8_scaled_mm_azp(
    out_dtype: torch.dtype,
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: torch.Tensor | None = None,
    azp_adj: torch.Tensor | None = None,
    azp: torch.Tensor | None = None,
) -> torch.Tensor:
    out = torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype, device=a.device)
    if bias is not None and bias.dim() == 1:
        bias = bias.unsqueeze(0)

    assert hctlass_scaled_gemm is not None, "hctlass scale op is not imported correctly"
    _, K = a.shape
    M, N = out.shape
    if scale_a.ndim == 1:
        scale_a = scale_a.unsqueeze(1)
    if scale_b.ndim == 1:
        scale_b = scale_b.unsqueeze(1)
    hctlass_scaled_gemm(
        [M, N, K],
        a,
        b.T.contiguous().T,
        out,
        scale_a,
        scale_b.T,
        bias,
        azp_adj=azp_adj,
        azp=azp,
    )
    return out


def hctlassEx_w8a8_scaled_mm_azp_fake(
    out_dtype: torch.dtype,
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: torch.Tensor | None = None,
    azp_adj: torch.Tensor | None = None,
    azp: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype, device=a.device)


direct_register_custom_op(
    op_name="hctlassEx_w8a8_scaled_mm_azp",
    op_func=hctlassEx_w8a8_scaled_mm_azp,
    mutates_args=[],
    fake_impl=hctlassEx_w8a8_scaled_mm_azp_fake,
    tags=(
        ()
        if is_torch_equal_or_newer("2.7.0")
        else (torch.Tag.needs_fixed_stride_order,)
    ),
)


# fp8 scaled mm
def hctlass_fp8_block_scaled_mm(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    out_dtype: torch.dtype,
    group_size: int = 128,
) -> torch.Tensor:
    M = A.shape[0]
    N = B.shape[0]
    K = B.shape[1]
    C = torch.zeros((M, N), dtype=out_dtype, device=A.device)
    if group_size not in (32, 128):
        raise ValueError(f"Unsupported FP8 group_size: {group_size}")
    if group_size == 32:
        if As.dtype != torch.float32 or Bs.dtype != torch.float32:
            raise ValueError("Block-32 scales must be FP32")
        if K % 32 or As.shape != (M, K // 32):
            raise ValueError("Expected A_scale shape [M, K/32]")
        if Bs.shape != ((N + 31) // 32, K // 32):
            raise ValueError("Expected B_scale shape [ceil(N/32), K/32]")

    scale_a_trans = As.T.contiguous()
    scale_b_trans = Bs.T.contiguous()
    assert hctlass_scaled_gemm is not None, "hctlass scale op is not imported correctly"
    hctlass_scaled_gemm(
        [M, N, K],
        A,
        B,
        C,
        scale_a_trans,
        scale_b_trans,
        None,
        is_blockwise=True,
        use_fp8=True,
        is_scale_a_1d=True,
        is_scale_b_1d=False,
        scale_a_layout="m-major",
        scale_b_layout="n-major",
        group_size=group_size,
    )
    return C


def hctlass_fp8_block_scaled_mm_fake(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    out_dtype: torch.dtype,
    group_size: int = 128,
) -> torch.Tensor:
    M = A.shape[0]
    N = B.shape[0]
    return torch.empty((M, N), dtype=out_dtype, device=A.device)


direct_register_custom_op(
    op_name="hctlass_fp8_block_scaled_mm",
    op_func=hctlass_fp8_block_scaled_mm,
    fake_impl=hctlass_fp8_block_scaled_mm_fake,
)


# w8a8 fused moe
def hctlassEx_fused_moe_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    filter_expert: bool = True,
) -> torch.Tensor:
    assert hctlass_moe_gemm is not None, "hctlass op is not imported correctly"
    c1 = c.view(-1, c.size(-1)).contiguous()

    hctlass_moe_gemm(
        a.size(0),
        b.size(1),
        a.size(1),
        b.size(0),
        EM,
        topk,
        a,
        b,
        c1,
        a_scales,
        b_scales,
        bias,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        filter_expert=filter_expert,
    )
    return c1.reshape(c.shape)


def hctlassEx_fused_moe_gemm_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    filter_expert: bool = True,
) -> torch.Tensor:
    return c


direct_register_custom_op(
    op_name="hctlassEx_fused_moe_gemm",
    op_func=hctlassEx_fused_moe_gemm,
    mutates_args=["c"],
    fake_impl=hctlassEx_fused_moe_gemm_fake,
    tags=(
        ()
        if is_torch_equal_or_newer("2.7.0")
        else (torch.Tag.needs_fixed_stride_order,)
    ),
)


# w4a8 fused moe
def hctlassEx_fused_moe_w4a8_get_kernel_m(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    num_valid_tokens: int,
    topk: int,
    group_size: int,
) -> int:
    assert hctlass_moe_gemm is not None, "hctlassMoeGEMM is not imported correctly"
    return hctlass_moe_gemm.get_kernel_m(
        a,
        b,
        c,
        num_experts,
        batch_size,
        N,
        K,
        topk,
        num_valid_tokens=num_valid_tokens,
        is_blockwise=True,
        group_size=group_size,
    )


def hctlassEx_fused_moe_w4a8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    num_valid_tokens: int,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool = True,
) -> torch.Tensor:
    assert hctlass_moe_gemm is not None, "hctlassMoeGEMM is not imported correctly"
    hctlass_moe_gemm(
        batch_size,
        N,
        K,
        num_experts,
        EM,
        topk,
        a,
        b,
        c,
        a_scales,
        b_scales,
        None,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        is_blockwise=True,
        group_size=group_size,
        filter_expert=filter_expert,
    )
    return c


def hctlassEx_fused_moe_w4a8_gemm_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    num_valid_tokens: int,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool = True,
) -> torch.Tensor:
    return c


direct_register_custom_op(
    op_name="hctlassEx_fused_moe_w4a8_gemm",
    op_func=hctlassEx_fused_moe_w4a8_gemm,
    mutates_args=["c"],
    fake_impl=hctlassEx_fused_moe_w4a8_gemm_fake,
    tags=(
        ()
        if is_torch_equal_or_newer("2.7.0")
        else (torch.Tag.needs_fixed_stride_order,)
    ),
)


# w4a8 fused_moe pergroup 32


def hctlassEx_fused_moe_w4a8_gemm_group32(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    num_valid_tokens: int,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool = True,
) -> torch.Tensor:
    assert hctlass_moe_gemm is not None, "hctlassMoeGEMM is not imported correctly"
    hctlass_moe_gemm(
        batch_size,
        N,
        K,
        num_experts,
        EM,
        topk,
        a,
        b,
        c,
        a_scales,
        b_scales,
        None,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        is_blockwise=True,
        group_size=group_size,
        is_scale_a_1d=True,
        is_scale_b_1d=True,
        filter_expert=filter_expert,
    )
    return c


def hctlassEx_fused_moe_w4a8_gemm_group32_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    num_valid_tokens: int,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool = True,
) -> torch.Tensor:
    return c


direct_register_custom_op(
    op_name="hctlassEx_fused_moe_w4a8_gemm_group32",
    op_func=hctlassEx_fused_moe_w4a8_gemm_group32,
    mutates_args=["c"],
    fake_impl=hctlassEx_fused_moe_w4a8_gemm_group32_fake,
    tags=(
        ()
        if is_torch_equal_or_newer("2.7.0")
        else (torch.Tag.needs_fixed_stride_order,)
    ),
)


def cutlass_moe_w4a8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    num_valid_tokens: int,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool = True,
) -> torch.Tensor:
    if group_size == 32:
        kernel = torch.ops.vllm.hctlassEx_fused_moe_w4a8_gemm_group32
    else:
        kernel = torch.ops.vllm.hctlassEx_fused_moe_w4a8_gemm

    return kernel(
        a,
        b,
        c,
        a_scales,
        b_scales,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_experts,
        batch_size,
        N,
        K,
        num_valid_tokens,
        EM,
        topk,
        mul_routed_weight,
        group_size,
        filter_expert=filter_expert,
    )


# w8a8 fp8 fused moe
def hctlassEx_fused_moe_w8a8_fp8_get_kernel_m(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    topk: int,
    block_shape: list[int] | None = None,
) -> int:
    assert hctlass_moe_gemm is not None, "hctlassMoeGEMM is not imported correctly"
    c1 = c.view(-1, c.size(-1))
    assert c1.is_contiguous(), "fused moe output buffer is not contiguous"
    kernel_m_kwargs: dict[str, Any] = {"use_fp8": True}
    if block_shape is not None:
        kernel_m_kwargs.update(
            is_blockwise=True,
            group_size=block_shape[1],
        )
    return hctlass_moe_gemm.get_kernel_m(
        a,
        b,
        c1,
        b.shape[0],  # num_experts
        a.shape[0],  # batch_size
        b.shape[1],  # N
        a.shape[1],  # k
        topk,
        **kernel_m_kwargs,
    )


def hctlassEx_fused_moe_w8a8_fp8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    block_shape: list[int] | None = None,
    filter_expert: bool = True,
) -> None:
    assert hctlass_moe_gemm is not None, "hctlassMoeGEMM is not imported correctly"
    c1 = c.view(-1, c.size(-1))
    assert c1.is_contiguous(), "fused moe output buffer is not contiguous"
    fp8_kwargs: dict[str, Any] = {
        "filter_expert": filter_expert,
        "use_fp8": True,
    }
    if block_shape is not None:
        a_scales = a_scales.T.contiguous()
        b_scales = b_scales.transpose(1, 2).contiguous()
        fp8_kwargs.update(
            is_blockwise=True,
            group_size=block_shape[1],
            is_scale_a_1d=True,
            is_scale_b_1d=False,
            scale_a_layout="m-major",
            scale_b_layout="n-major",
        )
    hctlass_moe_gemm(
        a.shape[0],  # m
        b.shape[1],  # n
        a.shape[1],  # k
        b.shape[0],  # num_expert
        EM,
        topk,
        a,
        b,
        c1,
        a_scales,
        b_scales,
        None,  # bias
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        **fp8_kwargs,
    )


def hctlassEx_fused_moe_w8a8_fp8_gemm_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    block_shape: list[int] | None = None,
    filter_expert: bool = True,
) -> None:
    return


direct_register_custom_op(
    op_name="hctlassEx_fused_moe_w8a8_fp8",
    op_func=hctlassEx_fused_moe_w8a8_fp8_gemm,
    mutates_args=["c"],
    fake_impl=hctlassEx_fused_moe_w8a8_fp8_gemm_fake,
    tags=(
        ()
        if is_torch_equal_or_newer("2.7.0")
        else (torch.Tag.needs_fixed_stride_order,)
    ),
)


def cutlass_moe_w8a8_fp8(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    block_shape: list[int] | None = None,
    filter_expert: bool = True,
) -> torch.Tensor:
    torch.ops.vllm.hctlassEx_fused_moe_w8a8_fp8(
        a,
        b,
        c,
        a_scales,
        b_scales,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        EM,
        topk,
        mul_routed_weight,
        block_shape,
        filter_expert,
    )

    return c


# -------------------------------------------------
# Note:
#
# It invokes hctlassEx python API directly.
# -------------------------------------------------
def cutlass_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    assert out_dtype is torch.bfloat16 or out_dtype is torch.float16
    assert bias is None or bias.numel() == b.shape[1] and bias.dtype == out_dtype

    # Massage the input to be 2D
    target_shape = (*a.shape[:-1], b.shape[1])
    a = a.view(-1, a.shape[-1])

    # out = torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype, device=a.device)

    out = torch.ops.vllm.hctlassEx_w8a8_scaled_mm_azp(
        out_dtype, a, b, scale_a, scale_b, bias
    )

    return out.view(*target_shape)


# -------------------------------------------------
# Note:
#
# It invokes hctlassEx python API directly.
# -------------------------------------------------
def cutlass_scaled_mm_azp(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    azp_adj: torch.Tensor,
    azp: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    assert b.shape[0] % 16 == 0 and b.shape[1] % 16 == 0
    assert out_dtype is torch.bfloat16 or out_dtype is torch.float16
    assert bias is None or bias.numel() == b.shape[1] and bias.dtype == out_dtype

    # Massage the input to be 2D
    target_shape = (*a.shape[:-1], b.shape[1])
    a = a.view(-1, a.shape[-1])
    assert azp is None or azp.numel() == a.shape[0]

    # out = torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype, device=a.device)
    out = torch.ops.vllm.hctlassEx_w8a8_scaled_mm_azp(
        out_dtype, a, b, scale_a, scale_b, bias, azp_adj, azp
    )

    return out.view(*target_shape)


# -------------------------------------------------
# Note:
#
# This is only supported in `_python_api_ops.py`.
# It invokes hctlassEx python API directly.
# -------------------------------------------------
def cutlass_fp8_block_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    group_size: int = 128,
) -> torch.Tensor:
    return torch.ops.vllm.hctlass_fp8_block_scaled_mm(
        a, b, scale_a, scale_b, out_dtype, group_size
    )


# -------------------------------------------------
# Note:
#
# It invokes hctlassEx python API directly.
# -------------------------------------------------
def cutlass_moe_mm_w8a8_get_kernel_m(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, topk: int
) -> int:
    assert hctlass_moe_gemm is not None, "hctlass op is not imported correctly"
    qa = a.to(torch.int8)
    qb = b.to(torch.int8)
    c1 = c.view(-1, c.size(-1)).contiguous()  # noqa: F841
    batch_size = qa.size(0)
    K = qa.size(1)
    num_experts = qb.size(0)
    N = qb.size(1)
    return hctlass_moe_gemm.get_kernel_m(
        qa, qb, c1, num_experts, batch_size, N, K, topk
    )


# -------------------------------------------------
# Note:
#
# It invokes hctlassEx python API directly.
# -------------------------------------------------
def cutlass_moe_mm_w8a8(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    bias: torch.Tensor | None,
    moe_weight: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    filter_expert: bool = True,
) -> torch.Tensor:
    assert bias is None, "hctlass api not support w8a8 with bias currently."
    torch.ops.vllm.hctlassEx_fused_moe_gemm(
        a,
        b,
        c,
        a_scales,
        b_scales,
        bias,
        moe_weight,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        EM,
        topk,
        mul_routed_weight,
        filter_expert=filter_expert,
    )


# support W4A8 Per-Channel  start
# Kernel M
def cutlass_moe_mm_w4a8_get_kernel_m_per_channel(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    K: int,
    num_valid_tokens: int,
    topk: int,
) -> int:
    batch_size = a.size(0)
    num_experts, N, _ = b.size()

    # a to int8
    a = a.to(torch.int8)
    b = b.view(dtype=torch.quint4x2)

    return hctlassEx_fused_moe_w4a8_get_kernel_m_per_channel(
        a=a,
        b=b,
        c=c,
        num_experts=num_experts,
        batch_size=batch_size,
        N=N,
        K=K,
        topk=topk,
    )


# support W4A8 Per-Channel
# GEMM
def cutlass_moe_mm_w4a8_per_channel(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    b_bias: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    filter_expert: bool = True,
) -> torch.Tensor:
    batch_size = a.size(0)
    num_experts = b.size(0)
    N = b.size(1)
    K = b.size(2) * 8

    return torch.ops.vllm.hctlassEx_fused_moe_w4a8_gemm_per_channel(
        batch_size=batch_size,
        N=N,
        K=K,
        num_experts=num_experts,
        EM=EM,
        topk=topk,
        a=a,
        b=b.view(dtype=torch.quint4x2),
        c=c,
        a_scales=a_scales,
        b_scales=b_scales,
        b_bias=b_bias,
        topk_weights=topk_weights,
        token_ids=token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        mul_routed_weight=mul_routed_weight,
        filter_expert=filter_expert,
    )


# end


def cutlass_moe_mm_bf16(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    EM: int,
    topk: int,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    scale_a: torch.Tensor | None,
    scale_b: torch.Tensor | None,
    bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    filter_expert: bool | None = True,
) -> torch.Tensor:
    return torch.ops.vllm.hctlassEx_fused_moe_bf16_gemm(
        batch_size,
        N,
        K,
        num_experts,
        EM,
        topk,
        A,
        B,
        C,
        scale_a,
        scale_b,
        bias,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        filter_expert,
    )


def cutlass_moe_mm_w4a16_get_kernel_m(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    K: int,
    num_valid_tokens: int,
    topk: int,
    group_size: int,
) -> int:
    batch_size = a.size(0)
    num_experts, N, _ = b.size()

    return hctlassEx_fused_moe_w4a16_get_kernel_m(
        a=a,
        b=b.view(dtype=torch.quint4x2),
        c=c,
        num_experts=num_experts,
        batch_size=batch_size,
        N=N,
        K=K,
        topk=topk,
        group_size=group_size,
    )


def cutlass_moe_mm_w4a16(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    b_scales: torch.Tensor,
    b_zp: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk: int,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool = True,
) -> torch.Tensor:
    batch_size = a.size(0)
    K = a.size(1)
    num_experts, N, _ = b.size()
    EM = token_ids.size(0)

    return torch.ops.vllm.hctlassEx_fused_moe_w4a16_gemm(
        batch_size=batch_size,
        N=N,
        K=K,
        num_experts=num_experts,
        EM=EM,
        topk=topk,
        a=a,
        b=b.view(dtype=torch.quint4x2),
        c=c,
        a_scales=None,
        b_scales=b_scales,
        b_bias=None,
        topk_weights=topk_weights,
        token_ids=token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        mul_routed_weight=mul_routed_weight,
        group_size=group_size,
        b_zp=b_zp,
        filter_expert=filter_expert,
    )


def hctlassEx_fused_moe_mxfp4_w4a16_get_kernel_m(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    topk: int,
) -> int:
    c1 = c.view(-1, c.size(-1))
    assert c1.is_contiguous(), "fused moe output buffer is not contiguous"
    assert hctlass_moe_gemm is not None, "hctlass op is not imported correctly"
    return hctlass_moe_gemm.get_kernel_m(
        a,
        b,
        c1,
        num_experts,
        batch_size,
        N,
        K,
        topk,
        is_blockwise=True,
        group_size=32,
        is_scale_ue8m0=True,
        is_b_e2m1fp4x2=True,
    )


def hctlassEx_fused_moe_mxfp4_w4a16_gemm(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    EM: int,
    topk: int,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor | None,
    b_scales: torch.Tensor,
    b_bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool,
) -> torch.Tensor:
    c1 = c.view(-1, c.size(-1))
    assert c1.is_contiguous(), "fused moe output buffer is not contiguous"
    assert hctlass_moe_gemm is not None, "hctlass op is not imported correctly"
    assert a_scales is None
    # The block scales are already N-major (``[experts, K / 32, N]``):
    # ``convert_weight_to_mxfp4_moe_kernel_format`` transposes them once, while
    # the weights are converted to the kernel format, where the same transpose
    # used to run on every forward.
    assert b_scales.dim() == 3 and b_scales.shape[0] == num_experts
    assert b_scales.shape[1] == K // group_size, (
        f"mxfp4 w4a16 block scales are not N-major: got shape "
        f"{tuple(b_scales.shape)} for K={K}, N={N}, group_size={group_size}"
    )
    assert b_scales.shape[2] == N
    assert b_scales.is_contiguous(), "mxfp4 w4a16 block scales are not contiguous"
    hctlass_moe_gemm(
        batch_size,
        N,
        K,
        num_experts,
        EM,
        topk,
        a,
        b,
        c1,
        a_scales,
        b_scales,
        b_bias,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        is_blockwise=True,
        group_size=group_size,
        filter_expert=filter_expert,
        use_fp8=True,
        is_scale_a_1d=True,
        is_scale_b_1d=True,
        scale_b_layout="n-major",
        is_scale_ue8m0=True,
        is_b_e2m1fp4x2=True,
    )
    return c1.reshape(c.shape)


def hctlassEx_fused_moe_mxfp4_w4a16_gemm_fake(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    EM: int,
    topk: int,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor | None,
    b_scales: torch.Tensor,
    b_bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool,
) -> torch.Tensor:
    return c


direct_register_custom_op(
    op_name="hctlassEx_fused_moe_mxfp4_w4a16_gemm",
    op_func=hctlassEx_fused_moe_mxfp4_w4a16_gemm,
    mutates_args=["c"],
    fake_impl=hctlassEx_fused_moe_mxfp4_w4a16_gemm_fake,
    tags=(
        ()
        if is_torch_equal_or_newer("2.7.0")
        else (torch.Tag.needs_fixed_stride_order,)
    ),
)


def cutlass_moe_mm_mxfp4_w4a16_get_kernel_m(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    K: int,
    topk: int,
) -> int:
    batch_size = a.size(0)
    num_experts, N, _ = b.size()

    return hctlassEx_fused_moe_mxfp4_w4a16_get_kernel_m(
        a=a,
        b=b.view(dtype=torch.quint4x2),
        c=c,
        num_experts=num_experts,
        batch_size=batch_size,
        N=N,
        K=K,
        topk=topk,
    )


def cutlass_moe_mm_mxfp4_w4a16(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk: int,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool = True,
) -> torch.Tensor:
    batch_size = a.size(0)
    K = a.size(1)
    num_experts, N, _ = b.size()
    EM = token_ids.size(0)

    return torch.ops.vllm.hctlassEx_fused_moe_mxfp4_w4a16_gemm(
        batch_size=batch_size,
        N=N,
        K=K,
        num_experts=num_experts,
        EM=EM,
        topk=topk,
        a=a,
        b=b.view(dtype=torch.quint4x2),
        c=c,
        a_scales=None,
        b_scales=b_scales,
        b_bias=None,
        topk_weights=topk_weights,
        token_ids=token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        mul_routed_weight=mul_routed_weight,
        group_size=group_size,
        filter_expert=filter_expert,
    )
