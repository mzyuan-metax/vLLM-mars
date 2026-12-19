# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

from .version import __version__, __version_tuple__  # noqa: F401


def collect_env() -> None:
    from vllm_mars.collect_env import main as collect_env_main

    collect_env_main()


########### platform plugin ###########
def register():
    """Register the HPCC platform."""
    return "vllm_mars.platform.HpccPlatform"


########### general plugins ###########
def _patch():
    import sys
    import vllm_mars.device_allocator.cumem

    sys.modules["vllm.device_allocator.cumem"] = vllm_mars.device_allocator.cumem
    import vllm_mars.patch.bugfix  # noqa: F401
    import vllm_mars.patch.enhancement  # noqa: F401
    import vllm_mars.patch.performance  # noqa: F401


def _out_of_tree():
    import vllm_mars.registry  # noqa: F401


def register_out_of_tree():
    _patch()
    _out_of_tree()


def register_model():
    from .models import register_model

    register_model()
