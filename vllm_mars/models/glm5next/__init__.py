# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
from .common.model import Glm5NextForCausalLM, Glm5NextForConditionalGeneration
# from .mtp import Glm5NextMTP

__all__ = [
    "HpccGlm5NextForCausalLM",
    "HpccGlm5NextForConditionalGeneration",
    # "Glm5NextMTP",
]
