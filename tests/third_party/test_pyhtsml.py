# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import pytest

from vllm_mars.utils import import_pyhtsml


def test_import_pyhtsml_resolves_plugin_vendored_module():
    module = import_pyhtsml()
    assert module.__name__ == "vllm_mars.third_party.pyhtsml"
    assert module.__file__.endswith("vllm_mars/third_party/pyhtsml.py")


@pytest.mark.requires_hpcc
def test_pyhtsml_reports_hpcc_devices_and_isa():
    module = import_pyhtsml()
    module.nvmlInit()
    try:
        count = module.nvmlDeviceGetCount()
        assert count > 0
        assert module.htSmlGetDeviceIsaVersion(0) > 0
    finally:
        module.nvmlShutdown()
