# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Load INT8 MoE configuration and MLA input-dtype compatibility at plugin
#     initialization. This initializer applies the patches by importing the child
#     modules.
#
# Affected versions: vLLM 0.30.0 (ced6857afa0e), reviewed 2026-10-12.
# Reviewed against: vLLM v0.34.0 (62d4bc3c7e33b1b6c906e233e6af2d3506c482ca).
#
# Remove at: All INT8 patches imported here have been removed or migrated to native
#     extension points.
# -----------------------------------------------------------------------------

from . import int8_moe_config  # noqa: F401
from . import mla_chunked_prefill  # noqa: F401
