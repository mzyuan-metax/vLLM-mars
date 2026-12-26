# mars/ 目录说明

本目录集中存放 vLLM-mars 移植项目新增的全部文件，与上游 vLLM 源码树（`vllm/`、
`csrc/`、`cmake/` 等保持上游原始结构）分离。插件实现位于仓库根目录的 `vllm_mars/`
包；本目录承载移植文档、测试、性能台账、环境与发布资产。

## 子目录与文件职责

| 路径 | 职责 |
| --- | --- |
| `README.md` | 本文件——mars/ 目录总说明 |
| `QUICK_START.md` | 快速上手：详细编译 / 验证 / 运行步骤（根目录 README 对应三节只保留可复制代码块） |
| `ENV.md` | 离线真机环境快照：SDK / toolchain / 环境变量 / 依赖安装来源 |
| `PERF.md` | 性能基准与优化台账（对照口径、实测绝对值、平台特性优化项） |
| `benchmarks/` | 性能基准脚本与原始结果数据 |
| `PROMPT.md` | 完整移植 / 构建 / 验证提示词（根目录 README「提示词」节的完整版） |
| `docs/` | 逐项支持 / 不支持清单、`PORT-HISTORY.md`、`KNOWN-ISSUES.md`、`PORT-DIFF.md`、`UPSTREAM-TRACK.md` |
| `reports/` | 测试覆盖率摘要清单 |
| `models/` | 按模型子目录的模型测试脚本与报告（推理框架） |
| `tests/` | 可复现测试代码（一键运行） |
| `scripts/` | 依赖安装 / 打包 / 构建 / 验证脚本 |
| `docker/` | 本版本 Docker 镜像构建定义（Dockerfile / build.sh / 依赖闭包 / 验证门禁） |

## 与其他文档的分工

- **仓库根 `README.md`**：面向用户的十节主入口文档（概述 / 特性 / 功能 / 提示词 /
  编译 / 验证 / 运行 / Requirements / Release / 免责声明），只放重要内容与可复制命令。
- **根 `AGENTS.md`**：约束、条件、过程描述、构建细节、踩坑规避、验证数据、已知限制、
  mars 版本标识与 SDK 版本号的唯一仓内载体。
- **`mars/` 本目录**：移植过程资产（文档 / 测试 / 性能 / 环境 / 发布脚本）的统一存放处。

## 维护技能

本目录的构建与验证遵循以下本地技能（技能不随仓库推送，仅列名称）：

- `mars-hpcc-github`——仓库 / 文档 / 发布 / 测试报告 / 目录结构总规范
- `mars-hpcc-offline-build`——离线真机编译与验证方法论
- `mars-hpcc-vllm`——vLLM-mars 迁移与项目专属约定
- `mars-hpcc-hcoplib`——配套算子库（`torch.ops._C` / `_moe_C`）维护