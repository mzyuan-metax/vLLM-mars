# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# -----------------------------------------------------------------------------
# Note: Provide a pyNCCL-compatible HCCL wrapper for mars distributed
#       communication.
#
# Affected versions: vLLM 0.30.0 (ced6857afa0e), reviewed 2026-10-12.
# Reviewed against: vLLM v0.34.0 (62d4bc3c7e33b1b6c906e233e6af2d3506c482ca).
#
# Remove at: Upstream distributed communication supports HCCL library symbols without
#     replacing the NCCL bindings.
# -----------------------------------------------------------------------------


from vllm_mars.patch.utils import patch
from vllm_mars.distributed.device_communicators.pynccl_wrapper import HCCLLibrary

patch("vllm.distributed.device_communicators.pynccl_wrapper", "NCCLLibrary")(
    HCCLLibrary
)
