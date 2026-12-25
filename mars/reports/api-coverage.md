# 函数 API / 算子覆盖清单（api-coverage）— vllm-mars（v0.30.0-dev 线）

> 五类覆盖之**函数 API/算子**类。状态四态同上；分母口径头部声明。

## 分母口径

分母 = 插件面契约实证（vllm_mars 插件包导入 = platform/plugin/patches 三件在位）；
算子面由 hcoplib（torch.ops 命名空间）承载，不在本仓分母（见 mars-hpcc-hcoplib
技能与 sglang-mars api-coverage 佐证口径）。

## 覆盖率结论（2026-12-25 真机契约 runner）

| 状态 | 数量 | 占比 |
|---|---|---|
| 支持 ✅ | 1 | — |
| 不支持 ❌ | 0 | — |
| 初判不支持 ⏳ | 0 | — |
| **覆盖率 = 1/(1+0)** | — | **100%**（插件面契约） |

## 支持（✅，1 项）

| 项 | 验证方式 |
|---|---|
| vllm_mars 插件包（platform/plugin/patches） | runner env 步 `import vllm_mars` rc=0 |

## 佐证面（不计分母）

- hcoplib `torch.ops.*` 命名空间在位（sglang-mars / vllm-omni-mars runner 佐证）。
- 0.30 线 e2e（omni 插件承载）：OMNI030_E2E_OK + 探针 12/12。

## 不支持（❌，0 项）/ 转支持（⬆️）

无。
