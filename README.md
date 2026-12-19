# vLLM-mars

## 概述

vLLM（高吞吐 LLM 推理与服务引擎）的 **Mars HTHPCC（hpcc）移植版**（本版本线）：以硬件插件
形态（`vllm_mars` 插件包）使 vLLM 运行于 Mars GPU。Mars 平台通过 HPCC 提供 CUDA-like
后端，经 cu-bridge 工具链（`nvcc`/`gnu` → `cucc` → `htcc`）在 Mars 硬件上给出接近原生的
CUDA 体验；插件按 vLLM 硬件插件 RFC 实现，是 vLLM 社区侧 Mars 后端的推荐接入方式。

> 上游源：[vllm-project/vLLM](https://github.com/vllm-project/vLLM)（Apache-2.0）。
> **Mars 版本**：`vllm0.35.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- vLLM 以硬件插件形态运行于 Mars GPU（HPCC CUDA-like 后端，cu-bridge 编译链）；
- Qwen4-35B-A3B 模型支持（`Qwen4MoeForConditionalGeneration` 注册为 Qwen4Exp 实现的别名，
  与上游 vLLM PR 对齐，含 `qwen4_moe*` 配置类）；
- 算子内核：生产路径由 hcoplib 算子库提供（`_C`/`_moe_C`）；亦支持构建仓内 csrc 原生扩展
  （`USE_PRECOMPILED_KERNEL=0`，需真实 cu-bridge 工具链）；
- 真卡完整生成 e2e 验证（真实 tokenizer：tokenize → attention/MoE → sampling → detokenize）；
- Docker 镜像部署：社区发布的镜像开箱即用。

**不支持 / 已知限制**：
- 本版本线 vLLM host 尚不提供 `tokenizer_mode="qwen4"`（原生 Qwen4 segment chat encoder）；
  真实 checkpoint 服务需相应 tiktoken tokenizer 资产与模型权重；
- 性能基准与全模型矩阵覆盖未开展。

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | master | 当前版本线：跟踪最新上游适配，已完成真卡验证（见 AGENTS.md） |
| `v0.35.0-dev` | v0.35.0 | 当前发布线：真卡 e2e 验证；Qwen4-35B-A3B 支持；hcoplib 算子库路径 |

## 编译

前置条件：HPCC SDK（提供 `cucc`/`htcc`、Mars 运行时与 cu-bridge 工具链）、对齐版本线的
torch 与 hcoplib 算子库、Python 环境（conda/venv）；完整环境与包装目录见
[AGENTS.md](AGENTS.md)。

```bash
source env.sh                          # HPCC / cu-bridge 工具链环境
pip install -r requirements/build.txt  # 构建依赖
pip install . --no-build-isolation     # 插件本体（或 python setup.py bdist_wheel 产出 wheel）
# vLLM host：同版本源码构建、空设备目标（切勿从 PYPI 安装 vllm）：
python tools/use_existing_torch.py
VLLM_TARGET_DEVICE=empty pip install . --no-build-isolation --no-deps
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
python -c "import vllm, vllm_mars; print(vllm.__version__, vllm_mars.__version__)"
# 平台插件应报告 Hpcc 平台；dummy 模型冒烟（脚本见 tools/models/*/run_serve.sh）：
vllm serve <dummy-model-dir> --load-format dummy
```

测试条件：Mars GPU 真卡（离线真卡机）；本版本线已用真实 tokenizer 完成完整生成 e2e
验证；逐项测试数据见 [AGENTS.md](AGENTS.md)。

## 运行

```bash
vllm serve <model>   # OpenAI 兼容 API
```

- Demo 案例：`tools/models/*/run_serve.sh` 提供 dummy 模型冒烟脚本；
- 模型：Qwen4-35B-A3B 已完成真实权重部署验证（TP 并行 + OpenAI API 生成成功），其余以
  AGENTS.md 记录为准；
- 算子性能：性能基准未开展（如实标注）。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0）；若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.