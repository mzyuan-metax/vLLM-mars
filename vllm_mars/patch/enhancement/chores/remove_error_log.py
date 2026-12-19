# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Select mars FlashAttention 2 without probing NVIDIA implementations, while
#     accepting the current upstream version-selection arguments. Rebind loaded
#     callers such as mm_encoder_attention that imported the old function.
#
# Affected versions: vLLM 0.30.0 (ced6857afa0e), reviewed 2026-10-12.
# Reviewed against: vLLM v0.34.0 (62d4bc3c7e33b1b6c906e233e6af2d3506c482ca).
#
# Remove at: Upstream FlashAttention version selection dispatches through the mars
#     platform without probing NVIDIA implementations.
# -----------------------------------------------------------------------------

"""Select mars FlashAttention without probing NVIDIA implementations.

Affected: vLLM 0.30.0 (ced6857afa0e). Remove when upstream dispatches FA
version selection through the platform. Keep its current keyword interface.
"""

from vllm_mars.v1.attention.backends.fa_utils import (
    get_flash_attn_version as _mars_get_flash_attn_version,
)
from vllm_mars.patch.utils import patch


@patch("vllm.v1.attention.backends.fa_utils")
def get_flash_attn_version(
    requires_alibi: bool = False,
    head_size: int | None = None,
    head_size_v: int | None = None,
    has_sinks: bool = False,
    requires_softcap: bool = False,
    kv_cache_block_size: int | None = None,
    supports_fa4_hd256: bool = False,
) -> int | None:
    return _mars_get_flash_attn_version(
        requires_alibi=requires_alibi,
        head_size=head_size,
        head_size_v=head_size_v,
        has_sinks=has_sinks,
    )
