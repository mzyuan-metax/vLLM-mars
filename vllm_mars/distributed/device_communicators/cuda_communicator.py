# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

# ------------------------------------------------------------------------
# Note: This file is for optimized dp ep all2all
#
# TODO(2026.Sept.1st): hccl all_gather hang
# ------------------------------------------------------------------------


from vllm.distributed.device_communicators.all_reduce_utils import (
    should_nccl_symm_mem_ag_rs,
)
from vllm.platforms import current_platform

import torch
from torch.distributed import ProcessGroup

from vllm_mars import envs as ht_envs
from vllm.distributed.device_communicators.cuda_communicator import (
    CudaCommunicator,
    logger,
)
from vllm.distributed.utils import StatelessProcessGroup


class HpccCommunicator(CudaCommunicator):
    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
        global_ranks: list[int] | None = None,
        global_world_size: int | None = None,
        tcp_store_group: StatelessProcessGroup | None = None,
        use_all2all: bool = False,
    ):
        super().__init__(
            cpu_group,
            device,
            device_group,
            unique_name,
            global_ranks,
            global_world_size,
            tcp_store_group,
            use_all2all=use_all2all,
        )
        # /------------------------  mars Modification -------------------------\
        if self.use_all2all:
            if ht_envs.VLLM_MARS_OPTIMIZED_DP_ALL2ALL and self.all2all_backend in (
                "naive",
                "allgather_reducescatter",
            ):
                from .all2all import HpccAgRsAll2AllManager

                self.all2all_manager = HpccAgRsAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
                logger.info_once(
                    "Hpcc override AgRsAll2AllManager to %s for better performance.",
                    self.all2all_manager.__class__.__name__,
                )
            elif self.all2all_backend == "deepep_high_throughput":
                from .all2all import HpccDeepEPHTAll2AllManager

                self.all2all_manager = HpccDeepEPHTAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
                logger.info_once(
                    "Hpcc override DeepEPHTAll2AllManager to %s for better performance or compatibility.",
                    self.all2all_manager.__class__.__name__,
                )
            elif self.all2all_backend == "deepep_low_latency":
                from .all2all import HpccDeepEPLLAll2AllManager

                self.all2all_manager = HpccDeepEPLLAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
                logger.info_once(
                    "Hpcc override DeepEPLLAll2AllManager to %s for better performance or compatibility.",
                    self.all2all_manager.__class__.__name__,
                )
        # \------------------------  mars Modification -------------------------/

    @contextmanager
    def symm_mem_all_gather(self, max_bytes: int) -> Generator[None]:
        """Routes all_gather through symmetric memory inside the context, so the
        all-gathers captured there launch no NCCL kernel, as a CUDA graph
        conditional body requires. The first use allocates a buffer for max_bytes
        of gathered output, collectively; later uses must fit in it."""
        from vllm.distributed.device_communicators.symm_mem import SymmMemAllGather

        if self.symm_mem_gather is None:
            self.symm_mem_gather = SymmMemAllGather(
                self.cpu_group, self.device, max_bytes
            )
        elif self.symm_mem_gather.max_bytes < max_bytes:
            raise ValueError(
                f"symm_mem_all_gather: {max_bytes} bytes requested, but the buffer "
                f"holds {self.symm_mem_gather.max_bytes}."
            )
        previous, self._all_gather_via_symm_mem = self._all_gather_via_symm_mem, True
        try:
            yield
        finally:
            self._all_gather_via_symm_mem = previous

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if self._all_gather_via_symm_mem:
            assert self.symm_mem_gather is not None
            return self.symm_mem_gather.all_gather(input_, dim)
        # Route uniform dim-0 all-gathers through NVLS symmetric memory when
        # enabled (mirrors reduce_scatter); otherwise fall back to the
        # PyNccl/base-class all-gather. Sequence parallelism's
        # gather-before-GEMM uses dim=0 with tp-aligned (uniform) shards.
        if dim < 0:
            dim += input_.dim()
        if dim == 0 and should_nccl_symm_mem_ag_rs():
            return self._all_gather_symm_mem(input_.contiguous())

        pynccl_comm = self.pynccl_comm
        if pynccl_comm is None or pynccl_comm.disabled:
            return super(CudaCommunicator, self).all_gather(input_, dim)

        # On ROCm, the base-class all_gather (all_gather_into_tensor) is faster
        # than the manual pynccl + torch.empty + movedim + reshape path below,
        # which adds a per-call output allocation and (for dim != 0) an extra
        # copy on every step. This is on the hot path for TP forward passes, so
        # keep ROCm on the base-class collective to avoid a decode regression.
        # /------------------------  mars Modification -------------------------\
        # workaround for the issue of multi node inference hanging
        if current_platform.is_hpcc():
            return super(CudaCommunicator, self).all_gather(input_, dim)
        # \------------------------  mars Modification -------------------------/

        input_size = input_.size()
        output_size = (input_size[0] * self.world_size,) + input_size[1:]
        output_tensor = torch.empty(
            output_size, dtype=input_.dtype, device=input_.device
        )
        pynccl_comm.all_gather(output_tensor, input_.contiguous())
        output_tensor = output_tensor.reshape((self.world_size,) + input_size)
        output_tensor = output_tensor.movedim(0, dim)
        return output_tensor.reshape(
            input_size[:dim]
            + (self.world_size * input_size[dim],)
            + input_size[dim + 1 :]
        )
