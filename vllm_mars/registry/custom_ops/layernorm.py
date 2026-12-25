# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm, RMSNormGated


@RMSNorm.register_oot
class HpccRMSNorm(RMSNorm):
    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)


@GemmaRMSNorm.register_oot
class HpccGemmaRMSNorm(GemmaRMSNorm):
    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)


@RMSNormGated.register_oot
class HpccRMSNormGated(RMSNormGated):
    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)
