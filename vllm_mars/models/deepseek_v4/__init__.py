# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

from vllm_mars.models.deepseek_v4.mars.model import DeepseekV4ForCausalLM  # type: ignore[assignment]
from vllm_mars.models.deepseek_v4.mars.mtp import DeepSeekV4MTP  # type: ignore[assignment]
from vllm_mars.models.deepseek_v4.mars.dspark import DSparkDeepseekV4ForCausalLM

__all__ = [
    "DeepSeekV4MTP",
    "DeepseekV4ForCausalLM",
    "DSparkDeepseekV4ForCausalLM",
]

