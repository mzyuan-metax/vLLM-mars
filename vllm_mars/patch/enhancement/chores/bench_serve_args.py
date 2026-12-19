# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Set the mars serving benchmark temperature default to 0.0 for deterministic
#     sampling while preserving upstream argument registration and explicit user values.
#
# Affected versions: vLLM 0.30.0 (ced6857afa0e), reviewed 2026-10-12.
# Reviewed against: vLLM v0.34.0 (62d4bc3c7e33b1b6c906e233e6af2d3506c482ca).
#
# Remove at: mars benchmark policy adopts the upstream temperature default instead of
#     requiring deterministic sampling by default.
# -----------------------------------------------------------------------------

"""Default mars serving benchmarks to deterministic sampling.

Affected: vLLM 0.30.0 (ced6857afa0e). Remove if benchmark policy adopts the
upstream temperature default (None). Keep all upstream arguments and validation.
"""

from vllm.benchmarks.serve import add_cli_args as _original_add_cli_args
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm_mars.patch.utils import patch


@patch("vllm.benchmarks.serve")
def add_cli_args(parser: FlexibleArgumentParser):
    result = _original_add_cli_args(parser)
    # /-------------------- mars Modification --------------------\
    parser.set_defaults(temperature=0.0)
    # \-------------------- mars Modification --------------------/
    return result
