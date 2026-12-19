# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import inspect

import torch

from vllm import _custom_ops as upstream_ops
from vllm_mars import _custom_ops as hpcc_ops
from vllm_mars._dummy_ops import dummy_ops
from vllm_mars.platform import HpccPlatform


def test_public_gptq_gemm_api_matches_upstream():
    HpccPlatform.import_kernels()
    assert hpcc_ops.gptq_gemm is upstream_ops.gptq_gemm
    assert list(inspect.signature(hpcc_ops.gptq_gemm).parameters) == [
        "a",
        "b_q_weight",
        "b_gptq_qzeros",
        "b_gptq_scales",
        "use_exllama",
        "use_v2_format",
        "bit",
    ]
    assert list(inspect.signature(hpcc_ops.mars_gptq_gemm).parameters) == [
        "a",
        "b_q_weight",
        "b_gptq_qzeros",
        "b_gptq_scales",
        "b_g_idx",
        "use_exllama",
        "bit",
        "group_size",
        "perm_space",
        "temp_space",
        "dtype_bf16",
    ]


def test_dummy_scheduler_metadata_contract():
    assert (
        dummy_ops.get_scheduler_metadata(
            batch_size=1,
            max_seqlen_q=1,
            max_seqlen_k=1,
            num_heads_q=1,
            num_heads_kv=1,
            headdim=64,
            cache_seqlens=torch.zeros(1, dtype=torch.int32),
        )
        is None
    )
