# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 hardware-isolated model entry point."""

from vllm_mars.registry.quant_config.deepseek_fp8 import (
    HpccDeepseekV41FP8Config as DeepseekV4FP8Config,
)

from vllm_mars.models.deepseek_v41.mars.dspark import DSparkDeepseekV4ForCausalLM
from vllm_mars.models.deepseek_v41.mars.vl_model import DeepseekV41ForCausalLM

__all__ = [
    "DSparkDeepseekV4ForCausalLM",
    "DeepseekV4FP8Config",
    "DeepseekV41ForCausalLM",
]
