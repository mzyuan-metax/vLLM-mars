# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Redirect NCCL and device-management utilities to mars equivalents.
#     Update loaded aliases, including pynccl_wrapper.find_nccl_library, so
#     importing the utilities before plugin activation cannot bypass discovery.
#
# Affected versions: vLLM 0.30.0 (ced6857afa0e), reviewed 2026-10-12.
# Reviewed against: vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
#
# Remove at: Upstream library and device-management discovery dispatches to HCCL and MX-
#     SMI on mars.
# -----------------------------------------------------------------------------

from vllm_mars.utils.hccl import find_hccl_library
from vllm_mars.utils import import_pyhtsml
from vllm_mars.patch.utils import patch

patch("vllm.utils.nccl", "find_nccl_library")(find_hccl_library)
patch("vllm.utils.import_utils", "import_pynvml")(import_pyhtsml)
