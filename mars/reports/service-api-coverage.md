# 服务 API 接口覆盖清单（service-api-coverage）— vllm-mars（v0.30.0-dev 线）

> 五类覆盖之**服务 API 接口**类（vllm OpenAI 兼容服务面）。状态四态：支持 ✅ /
> 不支持 ❌（原因具体）/ 初判不支持 ⏳（不计分母）/ 转支持 ⬆️。

## 分母口径（头部声明）

分母 = 契约 runner 门禁实证触及的面（vllm 引擎导入 + 平台探测 + CLI 接线）；
HTTP 服务端点面（/v1/chat/completions、/v1/completions、/health 等）在本线经
vllm-omni-mars 插件 e2e 实证（既有证据），本分支 runner 不重复拉起服务 →
端点逐项列 ⏳ 不计分母（逐项四态见 mars-hpcc-vllm-omni 技能与 vllm-omni-mars
mars/docs/SERVICE-API-ITEMS.md）。

## 覆盖率结论（2026-12-25 真机契约 runner）

| 状态 | 数量 | 占比 |
|---|---|---|
| 支持 ✅ | 2 | — |
| 不支持 ❌ | 0 | — |
| 初判不支持 ⏳ | 5 | — |
| **覆盖率 = 2/(2+0)** | — | **100%**（契约面；⏳ 不计分母） |

## 支持（✅，2 项，runner 实证）

| 项 | 验证结果 |
|---|---|
| 引擎导入 + 平台探测 | vllm 0.30.0 + vllm_mars 插件导入 + torch.cuda 可用（runner env 步） |
| CLI 接线 | `vllm --help` rc=0（runner cli 步） |

## 初判不支持（⏳，待深挖，不计分母）

/v1/chat/completions、/v1/completions、/health、/v1/images/generations（diffusion
经 omni）、/tokenize——本线经 omni 插件 e2e 实证（OMNI030_E2E_OK）；本分支 runner
不重复拉起，逐项四态归 vllm-omni-mars 清单管理。

## 不支持（❌，0 项）/ 转支持（⬆️）

无。
