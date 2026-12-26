# 版本移植记录（PORT-HISTORY）

逐版本记录 vLLM-mars 的移植基线、适配改动、性能优化与真卡验证结论。SDK 版本属环境
口径，允许在本 `mars/` 文档出现（根 README 禁 SDK 版本号）。

## 移植记录表

| 日期 | 上游版本 / 基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支 / tag |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-25 | `v0.36.0` tag | 3.10.2.6 | 插件树 `vllm_mars/` 0.35→0.36 三方合并（91 上游变更文件、64 冲突解决）；IR 算子优先级 inductor 感知（compile→native、eager→vllm_c）；MTP 改用 0.36 原生拒绝采样（退役 512-block triton patch）；接口对齐（`gptq_gemm` 移除、sampler 签名、GDN MTP 核 `enable_pdl`、UVA 张量视图）；量化线性内核（exllama/int8/fp8-block）守护跳过待重适配 | torch.compile + cudagraph 正常加载路径打通；MTP 投机解码 | 生成 e2e（qwen3 / qwen3_5）+ torch.compile + MTP 真卡验证通过；性能矩阵（compile+MTP+w8a8，5 模型）进行中 | `v0.36.0-dev`（tag `v0.36.0` 待发布） |
| 2026-12-26 | `v0.36.0-dev` 增量 | 3.10.2.6 | Qwen4-35B-A3B 修复×2：① 恢复 `Qwen4MoeForConditionalGeneration` → mars 实现注册条目（上游 ≥0.36 原生自带 Qwen4Exp 实现并映射该生产名；缺条目时主模型落入上游 nvidia 实现、与 mars MTP 实现在同一进程重复注册 `qwen4_exp_low_latency_gemm` 算子而崩溃）；② HC inject 权重恢复 `padding_size` 形式（显式第三输出段使 loader 期待不存在的 checkpoint 张量`.weight.2`，物理布局不变） | — | 算子注册冲突消除（真机实证）；修复②后完整权重加载待真机复核（随性能矩阵 Qwen4 块验证） | `v0.36.0-dev`（787bba9、8f467b6） |
| 2026-12-26 | 官方 `main`（`20a55dfe0f`） | 3.10.2.6 | main 线基线重建：v0.36.0-dev 树 + 官方 main 三方合并（75 上游变更文件、48 冲突解决）；含上述 Qwen4 修复；mxfp4 oracle 采用上游后端集（见 KNOWN-ISSUES §6） | — | 全树 compileall + import 核查与分支一致（零回归）；真机 e2e 待 main 线 venv | `main` |

## 早期版本（简述）

早期版本线的移植要点汇总于根 `README.md` 的发布说明与版本分支；其逐项适配 / 性能
明细早于本台账建立，未逐条回填。版本分支概览：

| 上游版本 | 分支 | 要点（据发布说明） |
| --- | --- | --- |
| v0.35.0 | （历史版本线） | 对齐 vLLM v0.35.0；新增 Qwen4-35B-A3B 支持；生成 e2e 真卡验证 |
| v0.34.0 | （历史版本线） | 对齐 vLLM v0.34.0；真卡验证（导入探针 + 生成 e2e） |
| v0.33.0 | `v0.33.0-dev` | 对齐 vLLM v0.33.0 |
| v0.32.0 | `v0.32.0-dev` | 以修正后的转换管线重适配（source release） |
| v0.30.0 | `v0.30.0-dev` | 对齐 vLLM v0.30.0 |
| v0.29.0 | （历史版本线） | 对齐 vLLM v0.29.0 |

## 转支持记录

「初判不支持 → 转支持」追踪表（项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 |
验证结果 | 提交）。

- 0.36.0 线暂无完整闭环的转支持项。候选跟踪：
  - torch.compile 下 vllm_c rotary（`rotary_embedding_out`）——初判不支持，待配套算子库
    补齐 out 变体后转支持（见 `KNOWN-ISSUES.md` §2）。
  - 量化线性内核（exllama/int8/fp8-block）——待重适配 0.36 线性内核框架（见
    `KNOWN-ISSUES.md` §1）。