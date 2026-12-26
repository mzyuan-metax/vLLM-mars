# 性能基准与优化台账（vLLM-mars 0.36.0-dev 线）

> 数据口径：真机 Mars GPU（2 卡），SDK 3.10.2.6，vllm-mars 0.36.0-dev + hcoplib 0.4.17
> （0.4.18 tag 已发布、wheel 待补）。原始指标数据（`vllm bench serve --save-result` JSON）
> 保留于 `mars/benchmarks/results_036/`（v2 口径）与 `results_036_v1/`（v1 口径）。

## 1. 测试方法（矩阵 v2 口径）

- **基准口径**：对齐 test-non.py 基准脚本——`num_prompts = 并发数`、OpenAI 兼容端点、
  `--ignore-eos`；每 cell 保存原始 JSON（含 mean/median/p99/std 的 TTFT/TPOT/ITL、
  output/peak/total token throughput、request throughput、duration、completed/failed）。
- **维度**：5 模型 × TP（1/2 卡）× 3 IO 对（3072×1024、1024×1024、256×256）×
  10 并发（1/2/3/4/8/16/32/40/64/128）；VLM 模型双组——文本组（LLM 能力，`/v1/completions`）
  + 多模态组（VLM 能力，`/v1/chat/completions` + `random-mm` 224×224 图像 bucket）。
- **高性能配置**：torch.compile + CUDA graphs（非 enforce_eager）；内置 MTP 模型启用 MTP
  投机解码（`num_speculative_tokens=2`，0.36 原生拒绝采样）；`max-model-len=8192`、
  `gpu-memory-utilization=0.90`（例外见 §4 配置注记）。
- **聚合**：`aggr_perf.py` 扫描结果树 → CSV（全字段）+ Markdown（摘要表）。
- **GPU 卫生**：serve 前空闲检查（排队不抢卡）；setsid 进程组启动、整组 kill、ht-smi 复核
  显存归零（避免孤儿 worker 占卡污染后续块）。

## 2. 模型盘点（/mnt/data1/models，2×64GB Mars GPU 口径）

### 2.1 已测（矩阵覆盖）

| 模型 | 规模 | 类型 | 量化 | TP | 备注 |
|---|---|---|---|---|---|
| Qwen3-32B | 62G | LLM（dense） | BF16 | 2 | 单卡放不下（62G > 57.6G 预算） |
| Qwen3-32B.w8a8 | 32G | LLM（dense） | W8A8（compressed-tensors） | 2 | 与 fp16 版对照量化收益 |
| Qwen3.5-4B | 8.8G | VLM + 内置 MTP | BF16 | 1、2 | GDN 线性注意力 + 全注意力混合 |
| Qwen3.8-27B | 52G | VLM + 内置 MTP | BF16 | 1、2 | 单卡受 Mamba cache block 预算约束（§4） |
| Qwen4-35B-A3B | 106G | VLM + 内置 MTP（MoE） | BF16 | 2 | Qwen4MoeForConditionalGeneration 生产名 |

### 2.2 可部署未测（后续候选）

| 模型 | 规模 | 类型 | 量化 | 可行 TP | 说明 |
|---|---|---|---|---|---|
| Qwen3-235B-A22B-W8A8 | 75G | LLM（MoE） | W8A8 | 2 | 75G < 115G 预算，可部署；大 MoE 候选 |
| Qwen3.5-122B-A10B | 92G | VLM（MoE） | BF16 | 2 | 92G < 115G 预算，可部署；大 VLM 候选 |
| Qwen3-30B-A3B-AWQ | 16G | LLM（MoE） | AWQ | 1 | 单卡可行；小 MoE 候选 |
| Qwen3-8B | 16G | LLM（dense） | BF16 | 1 | 单卡可行 |
| Qwen3-0.6B / Qwen3.5-0.8B | ~1.6G | LLM / VLM | BF16 | 1 | 冒烟级 |

### 2.3 不可部署（容量超限）

| 模型 | 规模 | 原因 |
|---|---|---|
| DeepSeek-V4-Flash-0731-W8A8 | 287G | > 2×64G 总显存 |
| Meta-Llama-3-70B | 132G | > 128G 总显存 |
| Qwen3-235B-A22B-AWQ | 116G | > 115.2G 预算（0.90×128G），临界超限 |
| MiniMax-H3 / MiniMax-H3-Image | 269G / 191G | 超容量；且为扩散模型（vllm-omni-mars 范畴） |

### 2.4 不适用本栈（omni/扩散/GGUF 范畴）

MiniMax-H3-Image（+LoRA/PEFT）、Qwen-Image-2.1、stable-diffusion-v1-5、Wan2.1-T2V-1.3B
（扩散/视频，见 vllm-omni-mars）；MiniMax-Music3、Qwen3-TTS-12Hz-1.7B（音频生成，omni 范畴）；
GGUF 变体（Qwen3.5-2B-GGUF、Qwen4-35B-A3B-GGUF/f16.gguf——非本栈服务路径）。

## 3. 结果数据

完整逐 cell 表：`results_036/report.md`（v2 口径，210 cell）与
`results_036_v1/report.md`（v1 口径，179 cell）；对应全字段 CSV 同目录。
原始 JSON 每 cell 一份（`<model>_tp<N>/<cell>.json`）。

**摘要表**（c1 列 = 1024×1024 延迟基线；peak = 最大 total throughput 及其配置；
口径列注明该块数据采集口径，v1 = `num_prompts=4×并发`，v2 = `num_prompts=并发`）：

| 模型 | TP | 模式 | 口径 | c1 out tok/s | c1 TTFT ms | c1 TPOT ms | peak total tok/s（配置） |
|---|---|---|---|---|---|---|---|
| Qwen3-32B | 2 | text | v1 | 35.2 | 275 | 28.2 | 4111（256×256 c128） |
| Qwen3-32B.w8a8 | 2 | text | v2 | 52.3 | 221 | 18.9 | 5136（256×256 c128） |
| Qwen3.5-4B | 1 | text | v1 | 250.1 | 85 | 3.9 | 8618（3072×1024 c32） |
| Qwen3.5-4B | 1 | mm224 | v1 | 215.5 | 119 | 4.5 | 7081（3072×1024 c128） |
| Qwen3.5-4B | 2 | text | v2 | 310.8 | 120 | 3.1 | 13020（3072×1024 c40） |
| Qwen3.5-4B | 2 | mm224 | v2 | 253.5 | 166 | 3.8 | 11276（3072×1024 c128） |
| Qwen3.8-27B | 1 | text | v2 | 62.2 | 366 | 15.7 | 572（3072×1024 c128） |
| Qwen3.8-27B | 1 | mm224 | v2 | 46.7 | 442 | 21.0 | 572（256×256 c64） |
| Qwen3.8-27B | 2 | text | v1 | 90.5 | 260 | 10.8 | 2696（3072×1024 c40） |
| Qwen3.8-27B | 2 | mm224 | v1 | 78.5 | 327 | 12.4 | 2425（3072×1024 c40） |
| Qwen4-35B-A3B | 2 | text | v2 | 182.4 | 179 | 5.3 | 4529（3072×1024 c64） |
| Qwen4-35B-A3B | 2 | mm224 | v2 | 131.1 | 204 | 7.4 | 3717（3072×1024 c40） |

### 3.1 关键对比

1. **量化收益（Qwen3-32B tp2，w8a8 vs fp16）**：输出吞吐 **×1.25–1.83**
   （3072×1024：c1 ×1.46 / c32 ×1.53 / c128 ×1.54；1024×1024 c128 ×1.83；256×256 c128 ×1.25）；
   高并发 TTFT 大幅下降（3072×1024 c128：28.9s vs 116.4s）。权重 32G vs 62G → 访存带宽优势。
   口径注：w8a8=v2、fp16=v1；np 口径敏感性实测中位比 ≈1.00（见第 5 条），跨口径对比近似成立。

2. **MTP 影响**：内置 MTP 模型（Qwen3.5/3.8/Qwen4）矩阵基线 = MTP 启用
   （`num_speculative_tokens=2`，0.36 原生拒绝采样）。Qwen4 tp2 实测平均接受长度 ~2.6
   （serve SpecDecoding metrics）。矩阵未含 MTP 关闭对照组——如需 MTP 增益定量，后续补测。

3. **TP 扩展**：
   - Qwen3.5-4B（小模型）：tp1→tp2 **×1.13–1.29**（温和——小模型非带宽受限）。
   - Qwen3.8-27B：c1 ×1.45；c32/c128 **×4.5–4.8**。注意：tp1 受 `--max-num-seqs 24`
     约束（Mamba cache 预算，§4），高并发 tp1 测量的是单卡容量受限下的排队行为；
     ×4.5+ 含约束叠加效应，非纯 TP 扩展比。tp2（无约束）peak 2696 vs tp1 572 tok/s。

4. **多模态开销（224×224 图像，同口径对照）**：输出吞吐 **×0.72–0.96**（典型 ×0.82–0.87），
   TTFT **×0.99–1.39**（典型 ×1.14–1.39）。图像输入代价约 13–28% 吞吐、14–39% TTFT
   （视觉编码器 + 更长 prefill）；跨模型（4B/27B/Qwen4）与跨 TP 表现一致。

5. **np 口径敏感性（v1 np=4×并发 vs v2 np=并发，w8a8 tp2 同 cell 20 对）**：
   v2/v1 输出吞吐比 mean=1.04、**median=1.00**、范围 0.91–1.38 → 口径选择对吞吐结论
   无实质影响（中位 ≈1）；支持本报告 v1/v2 混合口径数据可比（个别 cell 偏差至 ×1.38，
   归因低样本量采样波动）。

## 4. 配置注记（真机实证）

- **Qwen3.8-27B TP1**：单卡 Mamba cache block 预算 ~30（27B 权重占用后剩余），默认
  `max_num_seqs=256` 致 CUDA graph 捕获失败 → `--max-num-seqs 24`。高并发点（>30）测量
  的是排队行为，为单卡真实容量。
- **Qwen3.5-4B TP2**：`gpu-memory-utilization=0.90` 下 KV 池填满预算后预热 `logits.sort`
  临时 ~2.1GiB 确定性 OOM（两次复现）→ 该块改用 `0.80` + `PYTORCH_CUDA_ALLOC_CONF=
  expandable_segments:True`（吞吐结论不受影响：工作集远小于池容量）。TP1 与 27B TP2
  不受影响（每卡权重占用更大、池更小）。
- **孤儿 worker 占卡**：普通 kill 前端进程遗留 EngineCore/Worker 占显存（~60GB/卡），
  曾致后续块 OOM 误判——矩阵 v2 改用 setsid 进程组 + 整组 kill + ht-smi 复核。

## 5. 平台特性优化台账（优化空间评估）

本线工作 = 移植基线 + Qwen4 支持修复 + 性能矩阵基线建立；**暂无已完成的专项优化项**。
依据矩阵数据的优化空间评估（基线不是上限）：

| 候选项 | 依托平台特性 | 现状（实测） | 空间评估 |
|---|---|---|---|
| 27B tp1 高并发吞吐 | Mamba cache block 预算 / VMM | tp1 peak 572 tok/s（max-num-seqs 24 约束）vs tp2 2696 | 优化 Mamba cache 分配提升单卡并发预算；或确认单卡容量边界（排队行为即真实容量） |
| 量化路径扩展 | W8A8（compressed-tensors） | w8a8 ×1.25–1.83 vs fp16 已实证 | 向 27B/35B 模型扩展 w8a8/AWQ（大模型带宽受限，收益更大） |
| 视觉编码器开销 | hcDNN / flash_attn | mm224 吞吐 ×0.82–0.87 | profile 224×224 视觉编码器热点；评估量化视觉编码器 |
| 大 MoE 部署 | HCCL / hcoplib MoE kernels | Qwen4-35B-A3B tp2 peak 4529 tok/s | Qwen3-235B-A22B-W8A8（75G）可部署候选（§2.2） |

回退条件：暂无已完成优化项，无回退条目；候选项落地后逐项登记（优化前/后/收益/回退条件）。

## 6. 原始数据与复现

- 结果树：`mars/benchmarks/results_036/<model>_tp<N>/<cell>.json`（v2 口径 210 cell：
  w8a8_tp2 30、27B_tp1 60、Qwen4_tp2 60、4B_tp2 60）；`results_036_v1/`（v1 口径 179 cell：
  32B_tp2 30、w8a8_tp2 29（其中 20 cell 有效输出，用于 np 口径敏感性对照）、4B_tp1 60、
  27B_tp2 60）。
- 聚合表：`results_036/report.{md,csv}`、`results_036_v1/report.{md,csv}`。
- 脚本：`mars/benchmarks/perf_matrix_036_v2.sh`（主矩阵）、`perf_matrix_036_v2_supp.sh`
  （补充块，`BLOCKS`/`GPU_MEM_UTIL`/`ENFORCE_EAGER` 环境可覆盖）、`aggr_perf.py`（聚合）。
- 环境口径：`mars/ENV.md`；复现命令见各脚本头部注释。