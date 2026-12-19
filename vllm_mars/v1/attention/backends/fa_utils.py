# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

from vllm.v1.attention.backends.fa_utils import logger
from vllm.platforms import current_platform


if current_platform.is_out_of_tree():
    from vllm import _custom_ops as ops
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache  # noqa: F401

    reshape_and_cache_flash = ops.reshape_and_cache_flash
    compile_flash_attn_varlen_func_from_specs = None  # type: ignore[assignment]

    # HPCC doesn't use scheduler metadata (FA3 feature), provide stub
    def get_scheduler_metadata(*args: Any, **kwargs: Any) -> None:  # type: ignore[misc]
        return None


def get_flash_attn_version(
    requires_alibi: bool = False,
    head_size: int | None = None,
    head_size_v: int | None = None,
    has_sinks: bool = False,
    requires_softcap: bool = False,
    kv_cache_block_size: int | None = None,
    supports_fa4_hd256: bool = False,
) -> int | None:
    logger.info_once(
        "Using Hpcc version of flash attention, which only supports version 2."
    )

    # Note: In hpcc this need to be None since
    # mars flash_attn api does not have parameter
    # for `fa_version`.
    return 2


def uses_fa4_hd256_kernel(
    head_size: int | None, head_size_v: int | None = None
) -> bool:
    return False


def is_fa_version_supported(fa_version: int) -> bool:
    return fa_version == 2


def flash_attn_supports_kv_cache_dtype(
    kv_cache_dtype: str = "fp8_e4m3",
    *,
    requires_alibi: bool = False,
    head_size: int | None = None,
    head_size_v: int | None = None,
    has_sinks: bool = False,
    requires_softcap: bool = False,
    kv_cache_block_size: int | None = None,
    supports_fa4_hd256: bool = False,
) -> bool:
    # Hpcc does not support quantized kv for fa2 (but soon in fa3 in the future)
    # Currently set to false
    return False


def flash_attn_supports_quant_query_input() -> bool:
    return False


def flash_attn_supports_sinks() -> bool:
    # hpcc fa2 supports sinks only for gemma model
    return True


def flash_attn_supports_mla():
    return False


def is_flash_attn_varlen_func_available() -> bool:
    return True
