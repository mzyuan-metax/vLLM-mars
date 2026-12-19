# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
from vllm_mars.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonExperts as ht_TritonExperts,
)

from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonExperts as vllm_TritonExperts,
)

from vllm.model_executor.layers.fused_moe.fused_moe import (
    fused_experts as vllm_fused_experts,
    logger,
)
from vllm_mars.model_executor.layers.fused_moe.fused_moe import (
    fused_experts as ht_fused_experts,
)


import vllm_mars.envs as ht_envs


def get_triton_experts_cls():
    if ht_envs.USE_VLLM_TRITON_EXPERT:
        logger.info(
            "Using vLLM's fused MoE implementation for debugging and comparison."
        )
        return vllm_TritonExperts
    return ht_TritonExperts


def get_fused_experts_fn():
    if ht_envs.USE_VLLM_TRITON_EXPERT:
        logger.info(
            "Using vLLM's fused MoE implementation for debugging and comparison."
        )
        return vllm_fused_experts
    return ht_fused_experts
