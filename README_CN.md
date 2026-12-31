# vLLM-mars

[English](README.md)

## 1. 概述

vLLM-mars 是 vLLM 在 **Mars HTHPCC** 平台上的硬件插件：以 `vllm_mars` 插件包 + 运行时补丁层
让 vLLM 运行在 Mars GPU 上。平台经 cu-bridge 工具链（`nvcc`/`gnu` → `cucc` → `htcc`）提供
CUDA 兼容后端；生产路径的 GPU 内核由配套算子库 [hcoplib](https://github.com/mzyuan-metax/hcoplib)
提供（`USE_PRECOMPILED_KERNEL=1` 默认不编译本地原生扩展）。

> 上游源：[vllm-project/vllm](https://github.com/vllm-project/vllm)（Apache-2.0）。
> 插件遵循 vLLM 硬件插件 RFC（[hardware pluggable](https://github.com/vllm-project/vllm/issues/11162)、
> [plugin architecture](https://github.com/vllm-project/vllm/issues/19161)）。

### 版本

| 分支 | 上游版本 | 状态 | 要点 |
|---|---|---|---|
| `main` | vLLM v0.36.0 | 最新移植版本线（2026-12-31 自 `v0.36.0-dev` 上移）；已发布（tag `v0.36.0` + Release + wheel）；真卡验证（e2e + 性能矩阵 360/360 cell 入档） | 0.35→0.36 三方合并；MTP 原生拒绝采样；Qwen4-35B-A3B 修复；bench serve 客户端退出补丁 |
| `v0.36.0-dev` | vLLM v0.36.0 | 已发布（tag `v0.36.0` + Release + wheel）；性能矩阵 360/360 cell 入档 | 0.35→0.36 三方合并；MTP 原生拒绝采样；Qwen4-35B-A3B 修复 |
| `v0.35.0-dev` | vLLM v0.35.0 | 真卡 e2e 验证 | 新增 Qwen4-35B-A3B 支持 |
| `v0.34.0-dev` | vLLM v0.34.0 | 真卡验证（探针 + 生成 e2e） | |
| `v0.33.0-dev` | vLLM v0.33.0 | 历史版本线 | |
| `v0.32.0-dev` / `v0.30.0-dev` | vLLM v0.32.0 / v0.30.0 | 真卡验证版本线 | |
| `0.10.2` | vLLM v0.10.2 | 历史版本线 | |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记上游版本。

## 2. 特性

**支持**：

- Mars HTHPCC 平台插件：平台注册与探测（`is_hpcc`）、设备能力查询、HCCL 集合通信映射。
- 高性能路径：`torch.compile` + CUDA graphs 正常加载与捕获。
- MTP 投机解码：0.36 原生拒绝采样（Qwen3.5 / Qwen3.8 / Qwen4-35B-A3B 内置 MTP 头）。
- 张量并行：TP=1 / TP=2（多卡）；DP/all2all 优化路径。
- 量化后端（`fused_moe` oracle，内核由 hcoplib 提供）：FP8 weight-only-A、INT8（per-token 激活、
  masked MoE）、INT4/W4A16、MXFP4、未量化 BF16/FP16；W8A8 checkpoint 服务。
- 模型适配：Qwen3 系列（含 32B dense 与 w8a8 变体）、Qwen3.5（VLM+MTP）、Qwen3.8（VLM+MTP）、
  Qwen4-35B-A3B（Qwen4Exp/Qwen4Moe 生产名别名 + `qwen4_moe*` config 类）、DeepSeek-V4/V4.1、
  GLM-5-Next 等（各模型真卡验证状态见 [mars/reports/](mars/reports/)）。
- 多模态：VLM 模型经本插件服务；扩散/Omni 模型部署见
  [vllm-omni-mars](https://github.com/mzyuan-metax/vllm-omni-mars)。
- Mooncake KV cache 集成（早就绪通知优化）。

**不支持 / 已知限制**（逐项清单与原因见 [mars/docs/KNOWN-ISSUES.md](mars/docs/KNOWN-ISSUES.md)）：

- 量化线性内核待重适配：exllama、int8-scaled_mm、fp8-block-scaled_mm（0.36 框架变更，守护跳过）。
- FP8/FP4 相关能力受平台硬件门控；`torch.compile` 下 rotary 的 native IR out 变算子待配套算子库补齐。
- 不从 PyPI 安装 vllm host（CUDA 构建会在 hpcc 后端误触发运行时错误）；host 以空设备模式源码构建。

## 3. 功能

- **插件加载**：vLLM `platform_plugins` entry-point 注册 Hpcc 平台；导入即完成平台探测与内核绑定。
- **运行时补丁层**（`vllm_mars/patch/`）：bugfix / enhancement / models 三类猴子补丁，逐项审计见
  `patch/AUDIT.md`；不修改 vLLM host 源码。
- **量化 oracle**（`vllm_mars/model_executor/layers/fused_moe/oracle/`）：按模型量化配置自动选择
  mars 后端（fp8 / int8 / int_wna16 / mxfp4 / unquantized），`VLLM_MARS_*` 环境变量调优。
- **模型适配层**（`vllm_mars/models/`）：Qwen4Exp 超连接/QSA 稀疏注意力、DeepSeek V4 系列、
  GLM-5-Next 等 mars 专属实现与 Triton/hctlass 内核路由。
- **服务接口**：`vllm serve` OpenAI 兼容端点（`/v1/completions`、`/v1/chat/completions` 等）与上游一致。

**测试覆盖**（真机 Mars GPU；完整清单见 [mars/reports/](mars/reports/)）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 函数 API（平台插件注册面） | 1/1（100%） | [api-coverage.md](mars/reports/api-coverage.md) |
| 服务 API 接口 | 2/2（100%，多模态端点 224×224 矩阵全量覆盖） | [service-api-coverage.md](mars/reports/service-api-coverage.md) |

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机环境安装并验证 vLLM-mars，按序执行、每步报告结果、失败即止：
1. 检测运行环境：Mars GPU 驱动与 HTHPCC SDK 在位（ht-smi 可见设备）；
2. 获取源码：git clone 本仓库对应分支（main 或 vX.Y.Z-dev）；
3. 安装依赖：Python 3.12 环境，按 mars/requirements.txt 离线安装；
4. 构建安装：pip install -r requirements/build.txt && pip install . --no-build-isolation；
5. 运行验证：bash mars/tests/run_all.sh（导入探针 + 平台探测 + 注册核验）；
6. 运行 Demo 并验证：vllm serve <模型路径>，curl /v1/chat/completions 完成一次生成。
```

## 5. 编译

```bash
source env.sh                                # HPCC_PATH / cu-bridge / PATH / LD_LIBRARY_PATH
pip install -r requirements/build.txt        # 构建依赖（离线：本地 wheel 安装）
pip install . --no-build-isolation           # 安装 vllm-mars 插件
# 或产出分发 wheel：
python setup.py bdist_wheel                  # -> dist/vllm_mars-*.whl
```

vLLM host（空设备模式，勿从 PyPI 安装）：

```bash
git clone --depth 1 --branch v0.36.0 https://github.com/vllm-project/vllm.git
cd vllm && python tools/use_existing_torch.py
VLLM_TARGET_DEVICE=empty pip install . --no-build-isolation --no-deps
```

> 详细编译步骤、离线/air-gapped 流程与注意事项见 [mars/QUICK_START.md](mars/QUICK_START.md)；
> 依赖见第 8 节。

## 6. 验证

```bash
bash mars/tests/run_all.sh                   # 导入探针 + 平台探测 + 注册核验（真卡）
MODEL=<model_dir> bash mars/tests/run_all.sh # 生成 e2e（可加 SPEC_TOKENS=2 验 MTP）
```

> 详细验证条件与用法见 [mars/QUICK_START.md](mars/QUICK_START.md)；逐项清单见 [mars/docs/](mars/docs/)。

## 7. 运行（Demo）

```bash
vllm serve <model_dir> --tensor-parallel-size 2 --max-model-len 8192
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "<model_dir>", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32}'
```

> 详细运行说明（量化模型、MTP、多卡、离线环境）见 [mars/QUICK_START.md](mars/QUICK_START.md)；
> 服务脚本示例见 `tools/models/*/run_serve.sh`。

## 8. Requirements

**硬件**：Mars GPU（TP=2 服务 30B+ 模型需 2 卡；显存按模型规模计）。

**软件门槛**：HTHPCC SDK ≥ 3.10（最低版本约束；确切构建版本见 [AGENTS.md](AGENTS.md)）；Linux + Python 3.12。

**关键依赖**（完整精确版本见依赖文件，安装见 `mars/scripts/install_deps.sh`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch | 2.13.0 | 深度学习框架（mars 构建，见依赖文件） |
| [hcoplib](https://github.com/mzyuan-metax/hcoplib) | 0.4.18 | 推理算子库（`_C`/`_moe_C` 内核） |
| vllm（host） | 0.36.0 | 空设备模式源码构建 |
| transformers | 5.x | 模型定义与 tokenizer |

> SDK 版本仅以门槛形式出现；精确构建标识由依赖文件与 Release 附件承载。
> 依赖文件：[mars/requirements.txt](mars/requirements.txt)。

## 9. Release 情况

各版本以 tag 发布（`vX.Y.Z`），预编译 wheel 与配套 host wheel 见附件；见
[Releases](../../releases) 页。wheel 命名 `vllm_mars-<version>+hpcc<SDK>.torch<torch>-cp312-linux_x86_64.whl`
（本地段编码构建环境）。许可与引用：见 [LICENSE](LICENSE)（Apache-2.0）；
上游 vLLM 引用格式见其仓库。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.