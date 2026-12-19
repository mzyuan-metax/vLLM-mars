# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Expose the shared patch decorator for mars runtime compatibility modules. This
#     package initializer is infrastructure and does not install patches itself.
#
# Affected versions: mars patch infrastructure with vLLM 0.30.0
# Reviewed against: vLLM v0.34.0 (62d4bc3c7e33b1b6c906e233e6af2d3506c482ca).
#     (ced6857afa0e), reviewed 2026-10-12.
#
# Remove at: No mars runtime patch modules import the package-level patch decorator.
# -----------------------------------------------------------------------------

from .utils import patch

__all__ = [
    "patch",
]
