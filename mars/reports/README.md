# mars/reports/ — 测试覆盖率摘要

vLLM-mars 0.36.0 线测试覆盖率摘要。四态约定：**支持** ✅ / **不支持** ❌ / **初判不支持** ⏳（待深挖）/ **转支持** ⬆️。

> 说明：vLLM-mars 是 vLLM 的 Mars HTHPCC 平台插件（非算子库 / CLI 工具），故通用五类别中
> 「算子 / 函数 API / 命令行参数 / Web UI」多不适用；有意义的覆盖维度为**服务 API** 与
> **模型能力**，如下。GPU 内核由配套算子库提供（见 `mars/docs/PORT-DIFF.md`）。

## 服务 API（`vllm serve`，OpenAI 兼容）

| 端点 | 状态 | 验证 |
| --- | --- | --- |
| `/v1/completions`（文本） | ✅ 可用 | 性能矩阵实测：32B tp2、w8a8 tp2、27B tp1、Qwen4 tp2、4B tp1（3K/1K、1K/1K、256/256 × 并发 1-128） |
| `/v1/chat/completions`（多模态） | ✅ 可用 | 224×224 图像基准实测（VLM 双组：27B tp1、Qwen4 tp2 等 mm224 cell） |

## 模型能力

| 能力 | 状态 | 验证 |
| --- | --- | --- |
| 平台探测（`is_hpcc` / 平台插件注册） | ✅ 支持 | 真卡验证 |
| 生成 e2e（Qwen3 / Qwen3.5 系列） | ✅ 支持 | 真卡冒烟（qwen3 / qwen3_5）|
| MTP 投机解码（内置 MTP 模型） | ✅ 支持 | 真卡冒烟（0.36 原生拒绝采样）+ Qwen4 tp2 矩阵实测（平均接受长度 ~2.6）|
| torch.compile（inductor） | ✅ 支持 | 真卡冒烟（inductor 感知 native IR 优先级）|
| W8A8 量化（compressed-tensors） | ✅ 支持 | Qwen3-32B.w8a8 tp2 性能矩阵实测（30 cell）|
| FP8 量化 | ❌ 不支持 | 硬件门控（见 `mars/docs/KNOWN-ISSUES.md` §4）|

## 说明

- 完整性能矩阵（⑤）覆盖 5 模型 × 卡数 × 3 IO × 10 并发 × 文本/多模态；数据齐备后出
  `mars/PERF.md` 台账与完整测试报告。
- 逐项支持 / 不支持明细与规避见 `mars/docs/KNOWN-ISSUES.md`；验证 runner 见 `mars/tests/`。