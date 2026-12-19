# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Activate the Kimi-K3 CUDA-only GEMM workarounds.
#
# Affected versions: mars patch activation with vLLM 0.32.0 (5df63a7203cd),
# Reviewed against: vLLM v0.34.0 (62d4bc3c7e33b1b6c906e233e6af2d3506c482ca).
#     reviewed 2026-11-04.
#
# Remove at: The child patches are removed or migrates to a native platform hook.
# -----------------------------------------------------------------------------

from . import disable_low_latency  # noqa: F401
from . import disable_gemm_rs_ar  # noqa: F401
