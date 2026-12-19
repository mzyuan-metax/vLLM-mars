# AGENTS.md — vLLM-mars（`v0.30.0-dev` 版本线存档）

> 本文件为该旧版本线的**最小存档**，仅记录本分支的版本线事实；不含厂商源码细节与运维凭据。

## 1. 仓库概述

- **项目**：vLLM（高吞吐 LLM 推理与服务引擎），硬件插件形态（`vllm_mars` 插件包，HPCC
- **Mars 版本**：`vllm0.30.0-hpcc3.10.2.6`。
  CUDA-like 后端）；本版本线以 Docker 镜像部署为主。
- **目标栈**：Mars HTHPCC（hpcc）；GPU 泛称 Mars GPU。
- **分支**：`v0.30.0-dev`（本版本线，存档）；`main`（当前版本线，跟踪最新上游适配）。

## 2. 说明

- 本分支为旧版本线存档，未随分支记录源码构建命令与验证数据；完整构建指南、已知问题、
  验证状态与已知限制见主分支 AGENTS.md（仓库 main 分支根目录）。
- 迁移与发布规范见本地技能 `mars-hpcc-convert` / `mars-hpcc-vllm` / `mars-hpcc-offline-build` /
  `mars-hpcc-github`（技能不随仓推送，仅名字）。