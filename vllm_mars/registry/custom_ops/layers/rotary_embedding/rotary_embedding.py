# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
    DeepseekScalingRotaryEmbedding,
)


@RotaryEmbedding.register_oot
class HpccRotaryEmbedding(RotaryEmbedding):
    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)


@MRotaryEmbedding.register_oot
class HpccMRotaryEmbedding(MRotaryEmbedding):
    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)


@DeepseekScalingRotaryEmbedding.register_oot
class HpccDeepseekScalingRotaryEmbedding(DeepseekScalingRotaryEmbedding):
    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)
