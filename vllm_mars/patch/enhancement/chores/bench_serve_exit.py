# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Force-exit the `vllm bench serve` client process after the benchmark
#     result is printed and result files are written, so the process terminates
#     instead of hanging during interpreter teardown. On mars, importing the
#     benchmark client stack initializes the runtime GPU-context thread
#     infrastructure; tearing that context down at interpreter exit can block
#     in driver queue-block creation ioctls while a server context is active,
#     leaving the client process alive after complete results. Temporary
#     mitigation; the root cause is tracked separately on the runtime/driver
#     side.
#
# Affected versions: vLLM 0.36.0 (770a0d5e), reviewed 2026-12-28.
# Reviewed against: vLLM v0.36.0 (770a0d5e).
#
# Remove at: The runtime teardown hang is fixed and `vllm bench serve` exits
#     naturally on mars, verified by running a benchmark to completion without
#     this patch.
# -----------------------------------------------------------------------------

"""Terminate the bench serve CLI client after a completed benchmark.

The target CLI dispatch runs the benchmark, prints the result table and writes
optional result files, then returns. Upstream then relies on interpreter
shutdown to end the process. On mars that shutdown tears down the runtime GPU
context created by the client import chain, which can block indefinitely on
driver queue-block creation ioctls while a server context is active. This
patch flushes stdio and terminates the process directly after the benchmark
returns, keeping result output complete and leaving every other vLLM path
(the server, the engine and programmatic benchmark callers) unchanged.
"""

import argparse
import os
import sys

from vllm_mars.patch.utils import patch


def _force_exit(status: int = 0) -> None:
    """Flush stdio and terminate without running interpreter teardown."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)


@patch("vllm.entrypoints.cli.benchmark.serve", "BenchmarkServingSubcommand.cmd")
def cmd(args: argparse.Namespace) -> None:
    from vllm.benchmarks.serve import main as bench_main

    bench_main(args)
    # /-------------------- mars Modification --------------------\
    # Skip interpreter teardown of the mars runtime GPU context; all result
    # output has been printed and result files written by this point.
    _force_exit(0)
    # \-------------------- mars Modification --------------------/
