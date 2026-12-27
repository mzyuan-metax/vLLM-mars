# AGENTS.md — vllm-mars 0.36 镜像构建细则（mars/docker/）

> 通用镜像构建规范/物料/推送流程见 mars-hpcc-docker 仓根 AGENTS.md 与
> mars-hpcc-docker 技能。本文件记录 0.36 线镜像的构建决策、踩坑与发布台账。

## 1. 构建决策记录（0.36 线）

- **Dockerfile 入版本分支**：0.36 起镜像构建定义随 `v0.36.0-dev` 分支
  `mars/docker/` 维护（此前 0.35 线在 mars-hpcc-docker 仓 vllm-mars/ 目录）。
  系统 deb 工具包（debs/debs-toolchain/xcb-libs）不入本仓，构建时从构建机
  共享检出 `~/mars-hpcc-docker/vllm-mars/`（`DOCKER_KIT`）同步——deb 集跨
  版本线不变，避免大二进制入 git。
- **层复用设计**：底座层（debs/conda/驱动/SDK/torch）指令与 0.35 镜像
  逐字一致，版本 LABEL 移到构建末尾——BuildKit 全局构建缓存可命中底座层，
  0.36 重建只重跑闭包层及以上。wheels 目录新增 0.36 wheel 会使 torch 层
  bind-mount 校验和变化而重跑（数分钟，可接受）。
- **闭包来源**：`requirements-image-0.36.txt` = 0.35 线已验证闭包
  （125 pin）+ 0.36 增量：
    - `vllm==0.36.0`（host，empty 构建，无 .so）；
    - `vllm_mars==0.36.0+hpcc3.10.2.6.torch2.13.0`（从分支 tip 重建的 wheel
      `2aa5b1c0`，含 Qwen4 修复链 787bba9/8f467b6/83ffa5d/a99d6c3 +
      `hcHostAlloc_v0` 映射；Release 附件 wheel `b9bb6398` 缺 `_v0` 映射——
      构建树 divergence 所致，SDK 3.10.2.6 上 serve 插件加载即崩——已隔离；
      **2026-12-27 Release 附件已替换为重建版**：GitHub asset 950727823 /
      Gitee 4386214，双端下载回读 sha256 `2aa5b1c0fed81a44...` 一致）；
    - `hcoplib==0.4.18+ge95d202...`（分支 `mars/requirements.txt` 单一事实源
      pin；0.36 性能矩阵基线实测于 0.4.17——0.4.18 = 0.4.17 + GDN enable_pdl
      增量 + 版本 bump，e2e 覆盖 GDN 路径验证兼容性）；
    - `meteorjson==3.13.0`（host 0.36 新增依赖）；
    - mars eco 内核 13 件（apex/block_sparse_attn/causal_conv1d/
      dropout_layer_norm/flash_attn_3/mamba_ssm/qwen_sparse_attn/rotary_emb/
      sageattention/spargeattention/spconv/xformers/xentropy_cuda_lib，
      +mars3.10.2.6torch2.13）——与真机 0.36 矩阵 venv（omni035-venv）
      对齐；0.35 镜像未含这些包（其 e2e 仅 Qwen3.5-4B），0.36 门禁模型
      Qwen4（QSA）/Qwen3.8（GDN hybrid）依赖面更全。
- **共享依赖版本取向**：fastapi/lark/llguidance/setuptools/compressed-tensors
  等保持 0.35 闭包 pin（满足 0.36 上游 requirements 区间且为上游钉死值）；
  矩阵 venv 中这些包的漂移版本（omni 线引入）不随入镜像。
- **镜像 ENV 增量**（相对 0.35）：`USE_PRECOMPILED_KERNEL=1`（hcoplib 预编译
  内核默认路径）、`VLLM_WORKER_MULTIPROC_METHOD=spawn`、
  `HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3`（共享 GPU 防 htcc 探测挂起）。
- **WORKDIR /workspace**：打包规范 §2.5（2026-12-23）起所有镜像统一。

## 2. 踩坑记录

（沿用 mars-hpcc-docker/vllm-mars/AGENTS.md §2 全部条目；本目录新增：）

1. **wheels 物料目录是共享的**：0.36 wheel 入 `~/mars-hpcc-docker-materials/
   wheels/` 后，0.35 线复建同样吃到新 wheel（pip 按精确 pin 取版，无冲突）；
   但删除 0.35 wheel 会破坏 0.35 线复建——只增不删。
2. **物料默认路径不含 GPU 型号**（全仓红线）：build.sh 默认
   `/mnt/data1/pkgs/hpcc-sdk-<ver>` 与 `/mnt/data1/pkgs/mars-driver-<ver>-*.run`；
   构建机上以符号链接指向实际型号目录（运维侧建立，不入仓）。

## 3. 组件版本矩阵（0.36 线）

| 组件 | 版本 | 备注 |
|------|------|------|
| ubuntu | 22.04 | 离线包（同 0.35 线） |
| HPCC SDK | 3.10.2.6 | 同 0.35 线物料 |
| Mars 驱动 | 3.100.2 | 同 0.35 线物料（umd） |
| torch | 2.13.0+mars3.10.2.6 | cp312 linux_x86_64 |
| triton | 3.6.0+mars3.10.2.6torch2.13 | cp312 |
| vllm (host) | 0.36.0 | empty 构建（无 .so） |
| vllm_mars | 0.36.0+hpcc3.10.2.6.torch2.13.0 | v0.36.0 tag wheel（含 Qwen4 修复链） |
| hcoplib | 0.4.18+ge95d202.hpcc3.10.2.6.torch2.13 | abi3 |
| transformers | 5.25.1 | 0.36 区间 >=5.18.0,<5.28.0 |
| 闭包 | 141 pin | requirements-image-0.36.txt 精确 pin |

## 4. 发布记录

| 日期 | tag | 构建结果 | 验证 | 推送 |
|------|-----|----------|------|------|
| 2026-12-27 | `0.36.be83db9.hpcc3.10.2.6-torch2.13-py312-ubuntu22.04-amd64-RC270015` | ✅ 构建成功（36.5GB 磁盘/12.1GB 内容；底座层指令与 0.35 一致但版本 ARG 变更致全量重建；wheels 物料含从分支 tip 重建的 vllm_mars 0.36 wheel `2aa5b1c0`——Release 附件 wheel `b9bb6398` 缺 `hcHostAlloc_v0` 映射已隔离） | ✅ 构建时验证（torch/vllm/vllm_mars/hcoplib/platform_plugins=['mars']）；✅ 无卡探针（版本/WORKDIR/工具链/eco 导入）；✅ GPU 冒烟（matmul + qwen_sparse_attn/flash_attn/xformers 导入）；✅ Qwen3.8-27B tp1：bench 5 cell 24/25 指标 \|Δ\|≤5%（吞吐 ±3.1%/TPOT ±4.1%/MTP 逐 cell 一致）+ gen_e2e GEN_E2E_OK；✅ Qwen4-35B-A3B tp2：深预热定界 PASS（c1 ±1.3%/c8 ±4%/c16 -5.6% 双 io 对一致/c64 +15.8%/256x256 -0.8%；低并发 c2/c4 双向偏差=首触伪影，基线自身早期 cell 同被抬高 2-3.5×；TPOT 全 ≤+5.5%、MTP ±0.06） | ✅ **已推送 ACR**（digest sha256:8dbddecb...，2026-12-27 14:17） |

验证方法学备注：c16 运行间方差实证 -1.7%~-15.6%（三轮实测），单 cell 单次测量
（num_prompts=并发数）的方法学噪声底 ±5-15%；低并发 cell TTFT 对会话内位置敏感
（首触编译/图捕获代价），对比须控制预热状态（镜像基线预热序列：同 io 对 c1-c8 先行）。