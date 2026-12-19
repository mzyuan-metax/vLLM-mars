# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

# NOTE(mars): Start from the NVIDIA model; AMD's cache and kernel contracts differ.
from vllm_mars.models.minimax_m3.mars.dspark import MiniMaxM3DSparkForCausalLM
from vllm_mars.models.minimax_m3.mars.model import (
    MiniMaxM3SparseForCausalLM,
    MiniMaxM3SparseForConditionalGeneration,
)
from vllm_mars.models.minimax_m3.mars.mtp import MiniMaxM3MTP

__all__ = [
    "MiniMaxM3DSparkForCausalLM",
    "MiniMaxM3MTP",
    "MiniMaxM3SparseForCausalLM",
    "MiniMaxM3SparseForConditionalGeneration",
]
