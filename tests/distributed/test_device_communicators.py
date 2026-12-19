# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import ctypes

import pytest

from vllm_mars.distributed.device_communicators import all2all
from vllm_mars.distributed.device_communicators.cuda_communicator import HpccCommunicator
from vllm_mars.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm_mars.distributed.device_communicators.pynccl_wrapper import HCCLLibrary


def test_cuda_rt_library_maps_cuda_calls_to_hpcc_symbols():
    mapping = CudaRTLibrary.cuda_to_hpcc_mapping
    assert mapping["cudaMalloc"] == "hcMalloc"
    assert mapping["cudaMemcpy"] == "hcMemcpy"
    assert mapping["cudaIpcGetMemHandle"] == "hcIpcGetMemHandle"
    assert mapping["cudaHostRegister"] == "hcHostRegister"
    assert mapping["hcExtMallocWithFlags"] == "hcExtMallocWithFlags"


@pytest.mark.requires_hpcc
def test_cuda_rt_library_allocates_and_frees_hpcc_memory():
    library = CudaRTLibrary()
    ptr = library.cudaMalloc(4096)
    try:
        assert ptr.value
        library.cudaMemset(ptr, 0, 4096)
        library.cudaDeviceSynchronize()
    finally:
        library.cudaFree(ptr)


def test_hpcc_communicator_uses_plugin_class():
    assert HpccCommunicator.__module__ == "vllm_mars.distributed.device_communicators.cuda_communicator"


def test_hpcc_all2all_managers_override_upstream_dispatch():
    assert all2all.HpccAgRsAll2AllManager.__module__.startswith("vllm_mars.")
    assert all2all.HpccDeepEPHTAll2AllManager.__module__.startswith("vllm_mars.")
    assert all2all.HpccDeepEPLLAll2AllManager.__module__.startswith("vllm_mars.")


def test_hccl_library_uses_hpcc_symbol_namespace():
    exported_names = {function.name for function in HCCLLibrary.exported_functions}
    assert exported_names
    assert all(name.startswith("hccl") for name in exported_names)
    assert {"hcclGetVersion", "hcclAllReduce", "hcclAllGather"} <= exported_names
    assert not {name for name in exported_names if name.startswith("nccl")}
