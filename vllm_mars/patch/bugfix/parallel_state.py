# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Disable the send/recv all-gather optimization for the recorded HPCC PP
#     trap observed with DeepSeek-V4. This replaces GroupCoordinator globally,
#     so the workaround applies to every model using this communication path.
#
# Affected versions: vLLM 0.30.0 (ced6857afa0e), reviewed 2026-10-12.
# Reviewed against: vLLM v0.34.0 (62d4bc3c7e33b1b6c906e233e6af2d3506c482ca).
#
# Remove at: HPCC pipeline send/recv safely supports the upstream all-gather
#     optimization.
# -----------------------------------------------------------------------------

from vllm_mars.patch.utils import patch

from vllm.distributed.parallel_state import GroupCoordinator


@patch("vllm.distributed.parallel_state", "GroupCoordinator._should_use_all_gather")
def _should_use_all_gather(
    self,
    key: str,
    numel: int,
    all_gather_group: "GroupCoordinator | None",
    all_gather_tensors: dict[str, bool] | None,
) -> bool:
    return False
