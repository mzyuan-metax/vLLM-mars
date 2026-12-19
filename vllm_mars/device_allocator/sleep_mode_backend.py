# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HPCC sleep-mode backend registration."""

from __future__ import annotations

from vllm.device_allocator import MemAllocator
from vllm.device_allocator.sleep_mode_backend import (
    CuMemBackend,
    SleepModeBackendFactory,
)


class HpccMemBackend(CuMemBackend):
    """Resolve the target CuMemBackend contract through the HPCC allocator."""

    def _get_allocator(self) -> MemAllocator:
        from vllm_mars.device_allocator import get_mem_allocator_instance

        return get_mem_allocator_instance()


SleepModeBackendFactory.register_backend(
    "macamem",
    "vllm_mars.device_allocator.sleep_mode_backend",
    "HpccMemBackend",
)
