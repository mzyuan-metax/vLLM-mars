# 函数 API 覆盖清单（平台插件注册面）

vLLM-mars 作为 vLLM 硬件插件，对外函数 API = vLLM 插件契约面（entry-point 注册 + 平台接口实现）。
四态：支持 ✅ / 不支持 ❌ / 初判不支持 ⏳ / 转支持 ⬆️。

## 支持清单

| 接口 | 状态 | 验证方式 / 结果 |
|---|---|---|
| `vllm.platform_plugins` entry-point 注册（Hpcc 平台） | ✅ 支持 | `mars/tests/run_all.sh` 注册核验（真卡） |
| `current_platform.is_hpcc()` 平台探测 | ✅ 支持 | 导入探针 S0–S11（真卡） |
| 平台接口实现（设备能力 / 显存 / UUID / 集合通信映射） | ✅ 支持 | 生成 e2e + TP=2 多卡验证 |
| 量化 oracle 后端选择接口（fp8 / int8 / int_wna16 / mxfp4 / unquantized） | ✅ 支持 | W8A8 / BF16 模型服务验证；MXFP4 见 KNOWN-ISSUES §6（main 线） |

## 不支持清单

| 接口 | 状态 | 原因 |
|---|---|---|
| 量化线性内核接口（exllama / int8-scaled_mm / fp8-block-scaled_mm） | ❌ 不支持 | 0.36 框架变更待重适配（硬件门控之外的编译器/算子缺口，见 KNOWN-ISSUES §1） |

## 初判不支持（待深挖）

| 接口 | 状态 | 说明 |
|---|---|---|
| `torch.compile` 下 rotary native IR out 变体（`rotary_embedding_out`） | ⏳ | 待配套算子库补齐 out 变体后转支持（KNOWN-ISSUES §2） |

> 覆盖率：4/5（80%，不计初判项则 4/4 = 100%；初判 1 项待深挖）。
