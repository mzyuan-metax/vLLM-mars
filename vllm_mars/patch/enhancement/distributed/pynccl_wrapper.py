# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# -----------------------------------------------------------------------------
# Note: Provide a pyNCCL-compatible HCCL wrapper for mars distributed
#       communication.
#
# Affected versions: vLLM 0.30.0 (ced6857afa0e), reviewed 2026-10-12.
# Reviewed against: vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
#
# Remove at: Upstream distributed communication supports HCCL library symbols without
#     replacing the NCCL bindings.
# -----------------------------------------------------------------------------


from vllm_mars.patch.utils import patch
from vllm_mars.distributed.device_communicators.pynccl_wrapper import HCCLLibrary

patch("vllm.distributed.device_communicators.pynccl_wrapper", "NCCLLibrary")(
    HCCLLibrary
)
