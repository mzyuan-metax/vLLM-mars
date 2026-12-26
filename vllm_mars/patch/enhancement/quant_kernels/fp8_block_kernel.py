# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Add plugin-aware scaled-MM kernel dispatch for mars.
#
# Affected versions: vLLM 0.30.0 (ced6857afa0e), reviewed 2026-10-12.
# Reviewed against: vLLM v0.36.0.
#
# Remove at: Upstream register_linear_kernel supports fp8_block, allowing this entry to
#     move to the normal mars kernel registry.
#
# NOTE(mars): vLLM 0.36 renamed the fp8 block scaled-MM cutlass kernel base
#     (scaled_mm.cutlass.CutlassFp8BlockScaledMMKernel ->
#     fp8.cutlass.CutlassFp8BlockLinearKernel). The mars Hctlass fp8-block
#     kernel still targets the 0.35 base; skip this registration until it is
#     re-adapted. Non-quantized (bf16) paths do not use it.
# -----------------------------------------------------------------------------

import logging as _logging

_log = _logging.getLogger(__name__)

try:
    from vllm_mars.registry.linear_kernels.fp8 import (
        HctlassFp8BlockScaledMMKernel,
    )

    import vllm.model_executor.kernels.linear
    from vllm.platforms import PlatformEnum

    vllm.model_executor.kernels.linear._POSSIBLE_FP8_BLOCK_KERNELS.setdefault(
        PlatformEnum.OOT, []
    ).append(HctlassFp8BlockScaledMMKernel)
except Exception as _exc:  # noqa: BLE001
    _log.warning(
        "mars fp8-block scaled-MM kernel registration skipped "
        "(vllm 0.36 re-adaptation pending): %s",
        _exc,
    )