# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

from .version import __version__, __version_tuple__  # noqa: F401


def collect_env() -> None:
    from vllm_mars.collect_env import main as collect_env_main

    collect_env_main()


_GLOBAL_PATCH_APPLIED = False


def _ensure_global_patch():
    global _GLOBAL_PATCH_APPLIED
    if _GLOBAL_PATCH_APPLIED:
        return

    import vllm_mars.patch.torch_fix  # noqa: F401
    import vllm_mars.patch.bugfix  # noqa: F401
    import vllm_mars.patch.enhancement  # noqa: F401
    import vllm_mars.patch.models  # noqa: F401

    _GLOBAL_PATCH_APPLIED = True


def _out_of_tree():
    import vllm_mars.registry  # noqa: F401
    from vllm_mars.models import _register_hy_v4_configs

    _register_hy_v4_configs()


def _attn_backends():
    import vllm_mars.v1.attention.registry  # noqa: F401


########### platform plugin ###########
def register():
    """Register the HPCC platform."""
    return "vllm_mars.platform.HpccPlatform"


########### general plugins ###########


def register_out_of_tree():
    _ensure_global_patch()
    _out_of_tree()


def register_attn_backends():
    _ensure_global_patch()
    _attn_backends()


def register_model():
    from .models import register_model

    register_model()
