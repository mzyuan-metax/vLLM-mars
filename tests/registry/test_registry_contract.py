# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import pytest

from vllm.model_executor.layers.quantization import get_quantization_config

import vllm_mars.registry  # noqa: F401
import vllm_mars.registry.custom_ops.activation as activation_ops
import vllm_mars.registry.custom_ops.layernorm as layernorm_ops


QUANTIZATION_CLASSES = {
    "awq": "vllm_mars.registry.quant_config.auto_awq.HpccAutoAWQConfig",
    "auto_awq": "vllm_mars.registry.quant_config.auto_awq.HpccAutoAWQConfig",
    "gptq": "vllm_mars.registry.quant_config.auto_gptq.HpccAutoGPTQConfig",
    "auto_gptq": "vllm_mars.registry.quant_config.auto_gptq.HpccAutoGPTQConfig",
    "compressed-tensors": "vllm_mars.registry.quant_config.compressed_tensors.HpccCompressedTensorsConfig",
    "fp8": "vllm_mars.registry.quant_config.fp8.HpccFp8Config",
    "mxfp4": "vllm_mars.registry.quant_config.mxfp4.HpccMxfp4Config",
    "mxfp8": "vllm_mars.registry.quant_config.minimax_m3.HpccMiniMaxM3MxFp8Config",
    "modelopt_mxfp8": "vllm_mars.registry.quant_config.minimax_m3.HpccMiniMaxM3MxFp8Config",
    "deepseek_v4_fp8": "vllm_mars.registry.quant_config.deepseek_fp8.HpccDeepseekV41FP8Config",
    "moe_wna16": "vllm_mars.registry.quant_config.moe_wna16.HpccMoeWNA16Config",
}


@pytest.mark.parametrize(("method", "qualified_name"), QUANTIZATION_CLASSES.items())
def test_mars_quantization_config_registration(method, qualified_name):
    config_class = get_quantization_config(method)
    assert f"{config_class.__module__}.{config_class.__name__}" == qualified_name


OOT_LAYER_CONTRACTS = [
    ("RMSNorm", layernorm_ops.HpccRMSNorm),
    ("GemmaRMSNorm", layernorm_ops.HpccGemmaRMSNorm),
    ("RMSNormGated", layernorm_ops.HpccRMSNormGated),
    ("SiluAndMul", activation_ops.HpccSiluAndMul),
    ("GeluAndMul", activation_ops.HpccGeluAndMul),
    ("FastGELU", activation_ops.HpccFastGELU),
]


@pytest.mark.parametrize(("class_name", "replacement"), OOT_LAYER_CONTRACTS)
def test_out_of_tree_layer_registration_is_plugin_owned(class_name, replacement):
    from vllm.model_executor.custom_op import op_registry_oot

    assert op_registry_oot[class_name] is replacement


def test_registry_modules_import_without_precompiled_kernel_fallback():
    from vllm_mars.registry.linear_kernels import fp8, int8, mp, mxfp8
    from vllm_mars.registry.quant_config import (
        auto_awq,
        auto_gptq,
        compressed_tensors,
        deepseek_fp8,
        fp8 as quant_fp8,
        minimax_m3,
        moe_wna16,
        mxfp4,
    )

    modules = [
        fp8,
        int8,
        mp,
        mxfp8,
        auto_awq,
        auto_gptq,
        compressed_tensors,
        deepseek_fp8,
        quant_fp8,
        minimax_m3,
        moe_wna16,
        mxfp4,
    ]
    assert all(module.__file__ for module in modules)


# The upstream FP8 quantization tests exercise the registered quantizer.
# This configuration test needs no FP8 arithmetic.
@pytest.mark.parametrize(
    ("custom_ops", "enabled"),
    [
        (["all"], True),
        (["none", "+quant_fp8"], True),
        (["none"], False),
        (["all", "-quant_fp8"], False),
    ],
)
def test_registered_fp8_quantizer_respects_configuration(custom_ops, enabled):
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

    from vllm_mars.registry.custom_ops.layers.quantization.input_quant_fp8 import (
        QuantFP8 as HpccQuantFP8,
    )

    config = VllmConfig(compilation_config=CompilationConfig(custom_ops=custom_ops))
    with set_current_vllm_config(config):
        quantizer = QuantFP8(
            False, GroupShape.PER_TOKEN, use_ue8m0=False, compile_native=False
        )
    assert type(quantizer) is HpccQuantFP8
    expected = quantizer.forward_oot if enabled else quantizer.forward_native
    assert quantizer._forward_method == expected
