# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Provide a CUDA API compatibility wrapper backed by mars libraries.
#     Rebind loaded aliases such as all_reduce_utils.CudaRTLibrary so they use
#     HPCC symbols and the mars IPC handle layout too.
#
# Affected versions: vLLM 0.30.0 (ced6857afa0e), reviewed 2026-10-12.
# Reviewed against: vLLM v0.34.0 (62d4bc3c7e33b1b6c906e233e6af2d3506c482ca).
#
# Remove at: Upstream CUDA runtime bindings support HPCC library symbols and the
#     128-byte IPC-handle ABI.
# -----------------------------------------------------------------------------

"""This file is a pure Python wrapper for the cudart library.
It avoids the need to compile a separate shared library, and is
convenient for use when we just need to call a few functions.
"""

# this line makes it possible to directly load `libcudart.so` using `ctypes`
from vllm_mars.distributed.device_communicators.cuda_wrapper import (
    CudaRTLibrary,
    cudaIpcMemHandle_t,
)
from vllm_mars.patch.utils import patch

patch("vllm.distributed.device_communicators.cuda_wrapper", "cudaIpcMemHandle_t")(
    cudaIpcMemHandle_t
)

patch(
    "vllm.distributed.device_communicators.cuda_wrapper",
    "CudaRTLibrary",
)(CudaRTLibrary)
