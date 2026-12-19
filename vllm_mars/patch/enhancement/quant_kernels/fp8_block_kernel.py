# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Add plugin-aware scaled-MM kernel dispatch for mars.
#
# Affected versions: vLLM 0.30.0 (ced6857afa0e), reviewed 2026-10-12.
# Reviewed against: vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
#
# Remove at: Upstream register_linear_kernel supports fp8_block, allowing this entry to
#     move to the normal mars kernel registry.
# -----------------------------------------------------------------------------

from vllm_mars.registry.linear_kernels.fp8 import (
    HctlassFp8BlockScaledMMKernel,
)
from vllm.platforms import PlatformEnum


import vllm.model_executor.kernels.linear

vllm.model_executor.kernels.linear._POSSIBLE_FP8_BLOCK_KERNELS.setdefault(
    PlatformEnum.OOT, []
).append(HctlassFp8BlockScaledMMKernel)
