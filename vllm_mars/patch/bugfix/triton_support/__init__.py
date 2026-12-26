# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Load HPCC Triton autotuning compatibility at plugin initialization. This
#     initializer applies the patches by importing the child modules.
#
# Affected versions: vLLM 0.30.0 (ced6857afa0e), reviewed 2026-10-12.
# Reviewed against: vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
#
# Remove at: All Triton compatibility patches imported here have been removed or
#     migrated to native extension points.
# -----------------------------------------------------------------------------

from . import kda  # noqa: F401
from . import chunk_delta_h  # noqa: F401
from . import fused_moe_lora_shmem  # noqa: F401
# NOTE(mars): the rejection_sample triton patch is retired. vLLM 0.36 rewrote
# the speculative-decode rejection sampler natively (draft-temperature aware);
# it runs reliably on HPCC, and the 0.35-era 512-block replacement no longer
# matches the 0.36 _compute_local_logits_stats_kernel / _resample_kernel
# signatures. MTP uses the upstream rejection_sample now.
