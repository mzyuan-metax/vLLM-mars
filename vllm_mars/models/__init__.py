# SPDX-License-Identifier: Apache-2.0

from vllm import ModelRegistry


def register_model():

    ModelRegistry.register_model(
        "BaichuanForCausalLM",
        "vllm_mars.models.baichuan:BaichuanForCausalLM")

    ModelRegistry.register_model(
        "BaiChuanMoEForCausalLM",
        "vllm_mars.models.baichuan_moe:BaiChuanMoEForCausalLM")

    ModelRegistry.register_model(
        "Qwen2VLForConditionalGeneration",
        "vllm_mars.models.qwen2_vl:Qwen2VLForConditionalGeneration")

    ModelRegistry.register_model("DeepSeekMTPModel",
                                 "vllm_mars.models.deepseek_mtp:DeepSeekMTP")