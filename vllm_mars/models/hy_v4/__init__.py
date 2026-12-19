# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY V4 (``hy_v4``) model - mars entry point."""

from .mars.model import HYV4ForCausalLM
from .mars.vl_model import HYV4VLForConditionalGeneration

__all__ = ["HYV4ForCausalLM", "HYV4VLForConditionalGeneration"]
