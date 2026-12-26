#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# vllm-mars 离线依赖安装（mars-hpcc-github §6A.6）。从本地 wheelhouse 安装，
# 不访问公网。安装顺序遵循 mars-hpcc-offline-build 口径：torch/triton 先装，再
# 配套算子库 / vLLM host / vLLM-mars 插件 wheel，最后其余依赖。
#
# 环境口径（SDK / toolchain / 完整环境变量）见 mars/ENV.md。
#
# 用法:
#   WHEELHOUSE=<offline_wheel_dir> [VENV=<venv>] [REQS=<requirements.txt>] \
#       bash install_deps.sh
#
# 说明:
#   - 精确版本锁定以 requirements/common.txt（单一事实源）与 wheelhouse 内实际
#     wheel 为准；本脚本不硬编码版本号，交由 wheelhouse 解析。
#   - vLLM host wheel 以空设备模式从官方源码构建（GPU 内核由配套算子库提供）；
#     vLLM-mars 插件 wheel 在预编译内核模式（USE_PRECOMPILED_KERNEL=1）下打包 mars
#     原生内核。构建与运行时的该设置须一致。
set -eu

WHEELHOUSE="${WHEELHOUSE:?set WHEELHOUSE=<offline wheel dir>}"
VENV="${VENV:-$HOME/omni035-venv}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REQS="${REQS:-$REPO_ROOT/requirements/common.txt}"
PIP="$VENV/bin/python -m pip"
# shellcheck disable=SC2086
OFFLINE="--no-index --find-links $WHEELHOUSE"

echo "=== [1/4] torch / triton (install first) ==="
$PIP install $OFFLINE --no-deps torch triton

echo "=== [2/4] companion operator library (torch.ops._C / _moe_C) ==="
$PIP install $OFFLINE --no-deps hcoplib

echo "=== [3/4] vLLM host + vLLM-mars plugin wheels ==="
$PIP install $OFFLINE vllm vllm_mars

echo "=== [4/4] remaining dependencies ==="
if [ -f "$REQS" ]; then
  $PIP install $OFFLINE -r "$REQS"
else
  echo "WARN: requirements file not found: $REQS (skipped)"
fi

echo "INSTALL_DONE"
echo "Verify: MODEL=<model_dir> bash mars/tests/run_all.sh"