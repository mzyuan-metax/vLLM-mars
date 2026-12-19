# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import torch
from vllm.utils.nccl import logger
from vllm_mars import envs as ht_envs


def find_hccl_library() -> str:
    """
    We either use the library file specified by the `VLLM_NCCL_SO_PATH`
    environment variable, or we find the library file brought by PyTorch.
    After importing `torch`, `libnccl.so.2` or `librccl.so.1` can be
    found by `ctypes` automatically.
    """
    so_file = ht_envs.VLLM_HCCL_SO_PATH

    # manually load the nccl library
    if so_file:
        logger.info(
            "Found hccl from environment variable VLLM_NCCL_SO_PATH=%s", so_file
        )
    else:
        if torch.version.cuda is not None:
            so_file = "libhccl.so"
        else:
            raise ValueError("HCCL only supports HPCC backends.")
        logger.info_once("Found hccl from library %s", so_file)
    return so_file
