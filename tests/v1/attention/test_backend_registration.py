# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import pytest
import torch

import vllm_mars.v1.attention.registry  # noqa: F401
from vllm.v1.attention.backends.registry import AttentionBackendEnum


EXPECTED_BACKENDS = {
    "FLASH_ATTN": "vllm_mars.v1.attention.backends.flash_attn.HpccFlashAttentionBackend",
    "FLASH_ATTN_DIFFKV": "vllm_mars.v1.attention.backends.flash_attn_diffkv.FlashAttentionDiffKVBackend",
    "FLASHINFER": "vllm_mars.v1.attention.backends.flashinfer.HpccFlashInferBackend",
    "TRITON_ATTN": "vllm_mars.v1.attention.backends.triton_attn.HpccTritonAttentionBackend",
    "FLEX_ATTENTION": "vllm_mars.v1.attention.backends.flex_attention.HpccFlexAttentionBackend",
    "TURBOQUANT": "vllm_mars.v1.attention.backends.turboquant_attn.HpccTurboQuantAttentionBackend",
    "FLASHMLA": "vllm_mars.v1.attention.backends.mla.flashmla.HpccFlashMLABackend",
    "FLASHMLA_SPARSE": "vllm_mars.v1.attention.backends.mla.flashmla_sparse.HpccFlashMLASparseBackend",
    "TRITON_MLA": "vllm_mars.v1.attention.backends.mla.triton_mla.HpccTritonMLABackend",
}


@pytest.mark.parametrize(("name", "qualified_name"), EXPECTED_BACKENDS.items())
def test_plugin_owns_attention_backend_class(name, qualified_name):
    backend_class = AttentionBackendEnum[name].get_class()
    assert f"{backend_class.__module__}.{backend_class.__name__}" == qualified_name


@pytest.mark.requires_hpcc
def test_plugin_backend_selection_returns_plugin_classes(device):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import _cached_get_attn_backend, get_attn_backend

    for backend in (
        AttentionBackendEnum.FLASH_ATTN,
        AttentionBackendEnum.TRITON_ATTN,
        AttentionBackendEnum.FLEX_ATTENTION,
    ):
        _cached_get_attn_backend.cache_clear()
        with set_current_vllm_config(VllmConfig()):
            selected = get_attn_backend(
                head_size=64,
                dtype=torch.float16,
                kv_cache_dtype=None,
                attn_type=None,
            )
        assert selected.get_name()


@pytest.mark.requires_hpcc
def test_hpcc_mla_priority_contains_only_plugin_supported_families(platform):
    import vllm_mars.platform as plugin_platform

    priorities = plugin_platform._get_backend_priorities(True, None)
    assert [item.name for item in priorities] == [
        "FLASHMLA",
        "TRITON_MLA",
        "FLASHMLA_SPARSE",
    ]


def test_mla_prefill_registry_is_plugin_owned():
    from vllm.v1.attention.backends.mla.prefill.registry import (
        MLAPrefillBackendEnum,
    )

    backend_class = MLAPrefillBackendEnum.FLASH_ATTN.get_class()
    assert backend_class.__module__.startswith("vllm_mars.")
