# 快速上手

vLLM-mars 的编译、验证与运行步骤。环境口径（SDK / toolchain / 环境变量 / 依赖安装）
见 `mars/ENV.md`；项目约束、踩坑与完整构建细节见根 `AGENTS.md`。根 `README.md` 的
「编译 / 验证 / 运行」三节只保留可直接复制的代码块，本文件收录完整步骤与注意事项。

约定：`$VENV` 为隔离的 Python 虚拟环境（含 torch 与依赖）；`$HPCC_PATH` 为 SDK 安装
根（默认 `/opt/hpcc`）。所有命令在离线真机执行。

## 1. 编译

构建顺序（依赖自底向上）：

1. **配套算子库**（提供 `torch.ops._C` / `torch.ops._moe_C`）——按 `mars-hpcc-hcoplib`
   技能构建：`source env.sh` 后以 `cmake_hpcc` 编译，产出算子库 wheel 并装入 `$VENV`。
2. **vLLM host**——官方 vLLM 源码（对应版本 tag）以空设备模式构建纯 Python wheel
   （内核由算子库提供，不编译 vLLM 自带 .so）。
3. **vLLM-mars 插件**（`vllm_mars/`）——构建插件 wheel；预编译内核模式
   （`USE_PRECOMPILED_KERNEL=1`）下打包 mars 原生内核扩展。

工具链与要点：

- 设备端内核经 cu-bridge 编译链：`nvcc`/`gnu` → `cucc` → `htcc`（见 `ENV.md`）。
- **构建与运行时的 `USE_PRECOMPILED_KERNEL` 设置必须一致**（CUDA-only 的构建假设不适
  用于 Mars）。
- 构建为 CPU 密集：建议限核 + 降低优先级（如 `taskset -c <cores> nice -n 10`，相应
  调低并行 job 数），避免占满主机影响同机其他工作。
- 具体构建脚本与逐版本构建命令见根 `AGENTS.md` 构建指南；产物 wheel 命名遵循
  mars 版本标识规范。

## 2. 验证

安装后按以下顺序验证（真卡）：

**平台探测**（确认 mars 平台插件注册生效）：

```bash
$VENV/bin/python -c "from vllm.platforms import current_platform as p; \
print(type(p).__name__, p.is_hpcc(), p.get_device_name())"
```

**生成 e2e 冒烟**（小模型，单卡）：

```bash
$VENV/bin/python - <<'PY'
from vllm import LLM, SamplingParams
llm = LLM(model="<model_dir>", max_model_len=2048,
          gpu_memory_utilization=0.3, seed=0)
sp = SamplingParams(max_tokens=24, temperature=0.0)
for o in llm.generate(["The capital of France is"], sp):
    print(repr(o.outputs[0].text))
PY
```

**MTP 投机解码冒烟**（内置 MTP 的模型，如 Qwen3.5 / Qwen4 系列）：

```bash
$VENV/bin/python - <<'PY'
from vllm import LLM, SamplingParams
llm = LLM(model="<mtp_model_dir>", max_model_len=2048,
          gpu_memory_utilization=0.4, seed=0,
          speculative_config={"method": "mtp", "num_speculative_tokens": 2})
sp = SamplingParams(max_tokens=32, temperature=0.0)
for o in llm.generate(["The capital of France is"], sp):
    print(repr(o.outputs[0].text))
PY
```

验证要点：

- 冒烟脚本须带 `if __name__ == "__main__":` 守卫（vLLM 多进程 spawn 会重导入主模块）。
- 运行前导出 `ENV.md` 中的环境变量（`HPCC_PATH` 等缺失会导致导入期崩溃）。
- 真卡验证遵循「部署 → 占用 → 测试 → 释放」闭环：测试结束按 PID 精确释放 GPU 进程，
  复核显存归零；禁止 `pkill -f` 模式匹配。

## 3. 运行

**启动 OpenAI 兼容服务**（单卡 / 多卡张量并行）：

```bash
# 单卡
CUDA_VISIBLE_DEVICES=0 $VENV/bin/vllm serve <model_dir> \
    --served-model-name <name> --port 8000 --max-model-len 8192

# 双卡张量并行
CUDA_VISIBLE_DEVICES=0,1 $VENV/bin/vllm serve <model_dir> \
    --served-model-name <name> --tensor-parallel-size 2 --port 8000 --max-model-len 8192
```

**基准测试**（对已启动的服务，逐并发扫描）：

```bash
$VENV/bin/vllm bench serve \
    --host 127.0.0.1 --port 8000 --endpoint /v1/completions \
    --model <model_dir> --dataset-name random \
    --random-input-len 1024 --random-output-len 1024 \
    --max-concurrency 8 --num-prompts 32 \
    --save-result --result-dir <results_dir>
```

多模态基准（图像，`random-mm` 数据集 + 桶配置指定尺寸）：

```bash
$VENV/bin/vllm bench serve \
    --host 127.0.0.1 --port 8000 --endpoint /v1/chat/completions \
    --backend openai-chat --model <model_dir> --dataset-name random-mm \
    --random-mm-bucket-config '{(224, 224, 1): 1.0}' \
    --random-input-len 1024 --random-output-len 1024 \
    --max-concurrency 8 --num-prompts 32 --save-result --result-dir <results_dir>
```

运行要点：

- `vllm bench serve` 连接已启动的服务（不自行拉起服务）；`--model` 用本地模型路径
  （tokenizer 本地加载，离线环境不访问公网）。
- 结果 JSON 由 `--save-result --result-dir` 落盘；批量矩阵脚本与聚合见 `mars/benchmarks/`
  与 `mars/PERF.md`。
- 性能口径与原始数据保留要求见 `mars/PERF.md`。
## 运行时调优环境变量（`VLLM_MARS_*`）

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `HPCC_VLLM_ENABLE_HCTLASS_FUSED_MOE` | `1` | 启用 hctlass 融合 MoE 内核 |
| `VLLM_MARS_OPTIMIZED_DP_ALL2ALL` | `1` | 启用 combine allreduce all2all（优化 DP 路径） |
| `VLLM_MARS_ENABLE_FA_SPLIT_FORWARD` | `1` | flash-attention 前缀/解码拆分前向 |
| `VLLM_MARS_USE_FP8_WO_A` | `1` | FP8 weight-only-A 量化路径 |
| `VLLM_MARS_USE_QUANT_MAIN_PROJ` | `1` | main_proj 默认量化配置 |
| `VLLM_MARS_USE_SGL_FUSED_MOE_GROUPED_TOPK` | `0` | SGL 融合 MoE grouped top-k（DeepSeek/Kimi） |
| `VLLM_MARS_USE_FLASHINFER_SAMPLER` | `0` | 上游 FlashInfer top-k/top-p 采样器 |
| `VLLM_MARS_DISABLE_ASYNC_OUTPUT` | `1` | 禁用 MRV2 异步输出拷贝流 |
| `VLLM_MARS_ENABLE_MRV2_HWQ_BALANCING` | `0` | MRV2 异步输出 HPCC 队列均衡 |
| `VLLM_MARS_MASKED_INT8_MOE` | `1` | masked MoE + per-token INT8 激活 |
| `VLLM_MARS_SOURCE_PACKED_MOE` | `0` | source-ranked 融合 norm/quant/pack 传输 |
| `VLLM_MARS_NATIVE_MASKED_ACT` | `0` | hcoplib 原生融合激活/量化/pack 内核 |
| `VLLM_MARS_MOONCAKE_EARLY_READY` | `1` | Mooncake P worker 早就绪通知 |

模型/路径调优（直接读环境，默认值见括号）：`VLLM_MARS_QSA_OPTIMIZED` (1)、
`VLLM_MARS_QSA_TRITON_TOPK` (1)、`VLLM_MARS_QSA_SCORE_EARLY_EXIT` (1)、
`VLLM_MARS_DEEPEP_LL_FIXED_EXPERT_GEOMETRY` (0)、`VLLM_MARS_DEEPEP_LL_BUFFER_MAX_TOKENS` (0)、
`VLLM_MARS_SPARSE_MLA_INDEX_GROUP_USE_MAIN_STREAM` (1)、`VLLM_MARS_EPLB_EXPORT_PATH` 等。
构建/调试：`USE_PRECOMPILED_KERNEL`（默认 `1`，内核来自 hcoplib；`0` 编译仓内 csrc）、
`MAX_JOBS`、`NVCC_THREADS`、`CMAKE_BUILD_TYPE`、`VERBOSE`、`USE_VLLM_TRITON_EXPERT`（`0`，
对照 vLLM fused_moe 用）。
