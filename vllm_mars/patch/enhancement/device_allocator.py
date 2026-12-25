# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Redirect vLLM's lazy cumem imports to the HPCC allocator. Replacing only
#     the parent package attribute does not redirect submodule imports, and
#     importing the upstream allocator first can initialize CUDA-only bindings.
#
# Affected versions: vLLM 0.32.0 (5df63a7203), reviewed 2026-11-03.
# Reviewed against: vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
#
# Remove at: vLLM's allocator dispatch selects the HPCC implementation through a
#     supported platform hook for all allocation and worker-shutdown callers.
# -----------------------------------------------------------------------------

from vllm_mars.device_allocator import cumem
from vllm_mars.patch import patch

patch("vllm.device_allocator.cumem", replace_module=True)(cumem)
