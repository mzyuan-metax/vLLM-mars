# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Add `HPCC_VISIBLE_DEVICES` handling alongside `CUDA_VISIBLE_DEVICES`.
#
# Affected versions: vLLM 0.33.0
# Reviewed against: vLLM v0.34.0 (62d4bc3c7e33b1b6c906e233e6af2d3506c482ca).
#     (4ba787ec9959e566d3b587a796dff07673324da5).
#
# Remove at: Upstream worker launch propagates HPCC_VISIBLE_DEVICES natively and
#     preserves explicitly supplied visibility settings.
# -----------------------------------------------------------------------------

from vllm.utils.system_utils import update_environment_variables
from vllm_mars.patch.utils import patch


@patch(
    "vllm.v1.worker.worker_base",
    "WorkerWrapperBase.update_environment_variables",
)
def update_environment_variables_with_hpcc(
    self, envs_list: list[dict[str, str]]
) -> None:
    envs = envs_list[self.rpc_rank].copy()
    key = "CUDA_VISIBLE_DEVICES"
    # /------------------------  mars Modification -------------------------\
    if key in envs:
        envs.setdefault("HPCC_VISIBLE_DEVICES", envs[key])
    # \------------------------- mars Modification -------------------------/
    update_environment_variables(envs)
