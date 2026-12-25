# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import os

import pytest
import torch

# The plugin test suite validates native source kernels by default. Explicitly
# setting the variable to 1 remains possible for a separately approved hcoplib run.
os.environ.setdefault("USE_PRECOMPILED_KERNEL", "0")
os.environ.setdefault("VLLM_USE_V1", "1")

import vllm_mars

vllm_mars.register_out_of_tree()
vllm_mars.register_attn_backends()
vllm_mars.register_model()


@pytest.fixture(scope="session")
def platform():
    from vllm_mars.platform import HpccPlatform

    return HpccPlatform


@pytest.fixture(scope="session")
def device() -> torch.device:
    from vllm_mars.platform import HpccPlatform

    return torch.device(HpccPlatform.device_type)


def pytest_collection_modifyitems(config, items):
    marker = pytest.mark.requires_hpcc
    for item in items:
        if "requires_hpcc" in item.keywords:
            item.add_marker(marker)


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "requires_hpcc: test requires a live HPCC device"
    )


@pytest.fixture(autouse=True)
def _skip_without_hpcc(request):
    if request.node.get_closest_marker("requires_hpcc"):
        from vllm.platforms import current_platform

        if not current_platform.is_hpcc() or not torch.cuda.is_available():
            pytest.skip("requires a live HPCC device")
