# SPDX-License-Identifier: Apache-2.0
from vllm.model_executor.layers.activation import (FastGELU, FatreluAndMul,
                                                   GeluAndMul, MulAndSilu,
                                                   NewGELU, QuickGELU,
                                                   SiluAndMul, SwigluOAIAndMul)


@FatreluAndMul.register_oot
class HpccFatreluAndMul(FatreluAndMul):

    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)


@SiluAndMul.register_oot
class HpccSiluAndMul(SiluAndMul):

    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)


@MulAndSilu.register_oot
class HpccMulAndSilu(MulAndSilu):

    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)


@GeluAndMul.register_oot
class HpccGeluAndMul(GeluAndMul):

    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)


@SwigluOAIAndMul.register_oot
class HpccSwigluOAIAndMul(SwigluOAIAndMul):

    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)


@NewGELU.register_oot
class HpccNewGELU(NewGELU):

    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)


@FastGELU.register_oot
class HpccFastGELU(FastGELU):

    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)


@QuickGELU.register_oot
class HpccQuickGELU(QuickGELU):

    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)
