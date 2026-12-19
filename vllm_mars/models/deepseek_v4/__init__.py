# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

from .mars.model import DeepseekV4ForCausalLM  # type: ignore[assignment]
from .mars.mtp import DeepSeekV4MTP  # type: ignore[assignment]
from .mars.dspark import DSparkDeepseekV4ForCausalLM

__all__ = [
    "DeepSeekV4MTP",
    "DeepseekV4ForCausalLM",
    "DSparkDeepseekV4ForCausalLM",
]
