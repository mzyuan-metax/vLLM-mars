# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm_mars.models.glm5next.mars.ops.third_party.kda.kernels import (
    chunk_kda_with_fused_gate,
    fused_recurrent_kda,
)

__all__ = ["chunk_kda_with_fused_gate", "fused_recurrent_kda"]
