# 已知问题与规避

vLLM-mars 0.36.0 线的已知问题、限制与规避。每条：现象 → 根因 → 规避 → 影响版本 →
是否上游缺陷 → 状态。能力缺口（不支持项）与本文档的「问题/规避」分开记录；逐项支持 /
不支持清单见 `mars/docs/` 对应清单与 `mars/reports/`。

## 1. 量化线性内核待重适配（exllama / int8-scaled_mm / fp8-block-scaled_mm）

- **现象**：插件导入时这些自定义线性内核被守护跳过（日志
  `mars linear kernel '<name>' skipped (vllm 0.36 re-adaptation pending)`）。
- **根因**：vLLM 0.36 重组了线性内核框架——`mixed_precision/exllama` 移除、
  `scaled_mm/cutlass` 迁移为 `int8/cutlass` 与 `fp8/cutlass` 并重命名内核类。mars
  自定义内核仍面向 0.35 契约，故导入期安全跳过而非崩溃。
- **规避**：bf16 / 非量化路径不依赖这些内核，功能与性能不受影响；如需相应量化模型，
  需将 mars 内核重适配到 0.36 框架。
- **影响版本**：0.36.0 线。**是否上游缺陷**：否（上游框架重组）。
  **状态**：待重适配（不在本次性能测试集内）。

## 2. torch.compile 下 rotary 走 native IR 算子

- **现象**：torch.compile（inductor）路径下 `rotary_embedding` 使用 native 后端而非
  vllm_c；eager 路径使用 vllm_c。
- **根因**：0.36 IR 系统的 vllm_c rotary `functional_impl` 调用
  `torch.ops._C.rotary_embedding_out`（out 变体），配套算子库当前提供
  `rotary_embedding`（in-place）但未提供 out 变体。因此平台 IR 算子优先级采用
  inductor 感知策略：compile → native（可被 inductor 追踪），eager → vllm_c。
- **规避**：compile 与 eager 均正常生成、结果一致；如需 compile 下使用 vllm_c rotary，
  需配套算子库补充 `rotary_embedding_out`。
- **影响版本**：0.36.0 线。**状态**：compile 经 native 可用；vllm_c rotary（compile）
  待算子库补齐（初判不支持 → 待深挖）。

## 3. MTP 投机解码支持范围

- **Qwen3.5-4B / Qwen3.8-27B / Qwen4-35B-A3B**：内置 MTP（config
  `mtp_num_hidden_layers`），经 vLLM 0.36 原生拒绝采样在 Mars GPU 上验证可用
  （生成 e2e 通过）。
- **Qwen3-32B / Qwen3-32B.w8a8**：无内置 MTP。
- **历史**：0.35 线曾因 HPCC 上 `RESAMPLE_BLOCK_SIZE=1024` 触发 MTP 拒绝采样
  device-side 内存违规，而使用 512-block 的 triton 替换内核；0.36 原生拒绝采样已在
  Mars GPU 可靠运行，该替换内核已退役（改用上游实现）。

## 4. 量化格式支持

- **W8A8**（compressed-tensors：int8 权重 + int8 动态 token 激活）：支持。
- **FP8**：本平台不支持（硬件门控）；相应量化路径不提供。

## 5. 升级期接口对齐（0.35 → 0.36，已规避）

升级至 0.36 过程中对齐的上游接口变更（均已在插件侧规避，记录备查）：

- `gptq_gemm` 上游移除 → 插件 `_custom_ops` 不再 re-export（mars 自有
  `mars_gptq_gemm` 保留）。
- sampler `has_topp_only_rows` / `_sample_random` 签名变更 → 插件 gumbel /
  rejection 采样对齐 0.36 签名。
- GDN MTP 解码核 `fused_gdn_decode_post_conv_mtp` 新增 `enable_pdl` 参数 → 配套
  算子库已补齐（见 `mars-hpcc-hcoplib`）。
- `buffer_utils` 新增 UVA 张量视图需求 → 平台实现
  `get_accelerator_view_from_cpu_tensor`（经配套算子库的 host 视图算子）。

## 6. MXFP4 MoE oracle：main 线采用上游后端集（测试前需重适配）

main 线同步（v0.36.0 → 官方 main `20a55dfe0f`）时 `oracle/mxfp4.py` **保留 0.36 mars 版本**
（未采用上游重构版）：上游在 o36→main 间重构了该 oracle（B12X / FLASHINFER / DEEPGEMM 后端集合、
`_backend_activation_key` 等），但 mars 版本已删除 B12X 等定义，直接采用上游变更会产引用缺失；
且 mars TRITON 路由（`vllm_mars.model_executor.layers.fused_moe.experts.triton_moe`）是 mars
MXFP4 服务路径，上游版不含。当前性能矩阵模型集合不含 MXFP4 量化 MoE checkpoint，无实际影响；
**main 线测试 MXFP4 MoE 模型前需重适配**（在 mars 版本上对齐上游接口变更，保留 TRITON 路由；
另见 §1 量化内核重适配队列）。状态：待深挖。

## 7. Qwen3.5-4B TP2 预热显存预算（compile+cudagraph+MTP 配置）

`--gpu-memory-utilization 0.90` 下 KV 池填满至预算上限后，预热阶段 `logits.sort` 临时申请 ~2.1 GiB
确定性 OOM（两次复现数值一致，与遗留进程无关；TP1 与 27B TP2 因每卡权重占用更大、池更小而不受影响）。
规避：该配置改用 `--gpu-memory-utilization 0.80` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
（补充性能矩阵采用该配置；吞吐结论不受池大小影响，工作集远小于池容量）。状态：已规避。
