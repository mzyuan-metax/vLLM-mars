# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# NOTE(mars): vLLM 0.36 reorganized the linear-kernel framework
#     (mixed_precision/exllama removed; scaled_mm/cutlass -> int8|fp8/cutlass with
#     renamed kernel classes). These custom mars linear kernels still target the
#     0.35 contract; each is imported defensively and skipped when its vllm base
#     is unavailable, pending re-adaptation. Non-quantized (bf16) paths do not
#     use them.
import importlib as _importlib
import logging as _logging

_log = _logging.getLogger(__name__)

for _kernel in ("mp", "int8", "fp8", "mxfp8"):
    try:
        _importlib.import_module(f".{_kernel}", __name__)
    except Exception as _exc:  # noqa: BLE001
        _log.warning(
            "mars linear kernel %r skipped (vllm 0.36 re-adaptation pending): %s",
            _kernel,
            _exc,
        )