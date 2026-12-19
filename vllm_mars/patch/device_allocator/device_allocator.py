# SPDX-License-Identifier: Apache-2.0
import vllm
from vllm.logger import init_logger

logger = init_logger(__name__)

import vllm.device_allocator.cumem

from vllm_mars.device_allocator.cumem import (CuMemAllocator as
                                               ht_CuMemAllocator)

vllm.device_allocator.cumem.CuMemAllocator = ht_CuMemAllocator
