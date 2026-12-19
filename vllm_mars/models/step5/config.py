# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

from .envs import environment_variables


def configure_step5(vllm_config) -> None:
    additional = vllm_config.additional_config
    if isinstance(additional, dict):
        # vLLM includes additional_config in the compile and startup-plan hashes.
        factors = {
            name: read()
            for name, read in environment_variables.items()
            if name != "VLLM_MARS_STEP5_PREP_DEVICE_ASSERT"
        }
        vllm_config.additional_config = {
            **additional,
            "mars_step5_env": factors,
        }
