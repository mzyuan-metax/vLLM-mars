# vLLM-mars

## 概述

vLLM（高吞吐 LLM 推理与服务引擎）的 **Mars HTHPCC（hpcc）移植版**（本版本线）：以硬件插件
形态（`vllm_mars` 插件包）使 vLLM 无缝运行于 Mars GPU。HPCC 提供 CUDA-like 后端，在
Mars 硬件上给出接近原生的 CUDA 体验；插件按 vLLM 硬件插件 RFC 实现，是 vLLM 社区侧
Mars 后端的推荐接入方式。

> 上游源：[vllm-project/vLLM](https://github.com/vllm-project/vLLM)（Apache-2.0）。
> **Mars 版本**：`vllm0.32.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- vLLM 以硬件插件形态运行于 Mars GPU（HPCC CUDA-like 后端）；
- 遵循 vLLM 插件 RFC（Hardware pluggable；Enhancing vLLM Plugin Architecture）实现；
- Docker 镜像部署：社区发布的镜像开箱即用；
- 分支体系：`master` 跟踪上游 main；`vX.Y.Z-dev` 为 vLLM release 后创建的开发分支；
  `releases/vX.Y.Z` 为完成测试后发布的发布分支。

**不支持 / 已知限制**：
- 本版本线仅支持 Docker 镜像部署；其他 OS 环境的 Dockerfile 仍在测试中；
- 本分支未记录源码构建命令与验证数据，完整构建/验证指引见主分支 [AGENTS.md](AGENTS.md)。

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | master | 当前版本线：跟踪最新上游适配，已完成真卡验证（见 AGENTS.md） |
| `v0.32.0-dev` | v0.32.0 | Docker 镜像部署线；插件形态对齐同版本 vLLM |

## 编译

前置条件：本版本线以 Docker 镜像部署为主，未随分支提供源码构建命令；完整构建环境、
依赖与构建命令见主分支 [AGENTS.md](AGENTS.md)。

## 验证

本分支未记录验证数据；验证命令与真卡测试条件见主分支 [AGENTS.md](AGENTS.md)。

## 运行

```bash
# 使用社区发布的 Docker 镜像（开箱即用）启动容器后：
vllm serve <model>
```

- 部署形态：Docker 镜像部署（本版本线唯一受支持形态）；服务以 OpenAI 兼容 API 对外提供。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0）；若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.