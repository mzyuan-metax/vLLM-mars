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
## 3. 功能测试闭环与 runner 记录（2026-12-25，§5A；AGENTS 承载不写入 README）

| 日期 | 场景 | 结论 | 说明与处理 |
|---|---|---|---|
| 2026-12-25 | 一键 runner 入库（`mars/tests/run_all.sh`）+ 真机契约终验 | **ALL PASS**（契约面） | 契约探针：vllm（vllm_mars 插件）导入 + torch.cuda + `vllm_mars` 插件包导入 + `vllm --help` CLI；e2e 步门控 SKIP（本线既有证据：0.30 线 e2e 经 vllm-omni-mars 插件验证，OMNI030_E2E_OK + 探针 12/12，见 mars-hpcc-vllm-omni 技能 §6） |
| 2026-12-25 | 四态清单新增 | 在位 | `mars/reports/service-api-coverage.md` + `mars/reports/api-coverage.md`（分母口径头部声明；⏳ 不计分母） |
