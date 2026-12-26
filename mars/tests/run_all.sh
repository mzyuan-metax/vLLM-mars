#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# vLLM-mars 真卡验证 runner — 平台探测 + 生成 e2e + MTP 冒烟（可复现，一键）。
#
# 用法:
#   MODEL=<model_dir> bash run_all.sh                     # 生成 e2e
#   MODEL=<mtp_model_dir> SPEC_TOKENS=2 bash run_all.sh   # 生成 + MTP 投机解码
#
# 可覆盖环境变量: VENV / HPCC_PATH / CUDA_VISIBLE_DEVICES / SPEC_TOKENS。
# 环境口径（SDK / toolchain / 完整环境变量）见 mars/ENV.md。
# 遵循真机 GPU「部署 → 占用 → 测试 → 释放」闭环：测试结束按 PID 精确释放进程、
# 复核显存归零；禁止 pkill -f 模式匹配。
set -eu

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${VENV:-$HOME/omni035-venv}"
: "${MODEL:?set MODEL=<model_dir> (a local model directory)}"

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export CUCC_PATH="$HPCC_PATH/tools/cu-bridge"
export CUDA_PATH="$CUCC_PATH"
export PATH="$CUDA_PATH/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$CUCC_PATH/tools:$CUCC_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/lib:$HPCC_PATH/ompi/lib:$HPCC_PATH/htgpu_llvm/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "=== [1/2] platform probe ==="
"$VENV/bin/python" -c "from vllm.platforms import current_platform as p; print('PLATFORM:', type(p).__name__, '| IS_HPCC:', p.is_hpcc(), '| DEVICE:', p.get_device_name())"

echo "=== [2/2] generation (+ MTP if SPEC_TOKENS>0) smoke ==="
export MODEL
"$VENV/bin/python" "$HERE/smoke_gen.py"

echo "RUN_ALL_OK"