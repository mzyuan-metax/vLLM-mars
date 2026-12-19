# SPDX-License-Identifier: Apache-2.0

import sys

import vllm
from vllm.logger import init_logger

from vllm_mars import _custom_ops as _mars_custom_ops

logger = init_logger(__name__)

vllm._custom_ops = _mars_custom_ops
