# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Activate static EPLB hooks once through the normal mars patch imports.
#
# Affected versions: Reviewed vLLM v0.33.0 (4ba787ec9959).
# Reviewed against: vLLM v0.34.0 (62d4bc3c7e33b1b6c906e233e6af2d3506c482ca).
#
# Remove at: Static EPLB uses native upstream lifecycle hooks.
# -----------------------------------------------------------------------------
from . import static_eplb  # noqa: F401
