# AGENTS.md — vLLM-mars（`0.10.2` 版本线存档）

> 本文件为该旧版本线的**最小存档**，仅记录本分支的版本线事实；不含厂商源码细节与运维凭据。

## 1. 仓库概述

- **项目**：vLLM（高吞吐 LLM 推理与服务引擎），硬件插件形态（`vllm_mars` 插件包，HPCC 后端）。
- **Mars 版本**：`vllm0.10.2-hpcc3.10.2.6`。
- **目标栈**：Mars HTHPCC（hpcc）；GPU 泛称 Mars GPU。
- **分支**：`0.10.2`（本版本线，存档）；`main`（当前版本线，跟踪最新上游适配）。

## 2. 说明

- 本分支为旧版本线存档，未随分支记录完整构建/验证资料；完整构建指南、已知问题、验证状态
  与已知限制见主分支 AGENTS.md（仓库 main 分支根目录）。
- 迁移与发布规范见本地技能 `mars-hpcc-convert` / `mars-hpcc-vllm` / `mars-hpcc-offline-build` /
  `mars-hpcc-github`（技能不随仓推送，仅名字）。