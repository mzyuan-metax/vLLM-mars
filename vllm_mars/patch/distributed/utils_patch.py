# SPDX-License-Identifier: Apache-2.0

import torch
import vllm
from vllm import envs, logger
from vllm.logger import init_logger

from vllm_mars.utils import find_hccl_library, import_pyhtml

vllm.utils.find_nccl_library = find_hccl_library
vllm.utils.import_pynvml = import_pyhtml
