# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Load mars device-visibility, benchmark-default, benchmark-exit and
#     FlashAttention compatibility at plugin initialization. This initializer
#     applies the patches by importing the child modules.
#
# Affected versions: vLLM 0.30.0 (ced6857afa0e), reviewed 2026-10-12.
# Reviewed against: vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
#
# Remove at: All miscellaneous compatibility patches imported here have been removed or
#     migrated to native extension points.
# -----------------------------------------------------------------------------

from . import hpcc_visible_device  # noqa: F401
from . import bench_serve_args  # noqa: F401
from . import bench_serve_exit  # noqa: F401
from . import remove_error_log  # noqa: F401
