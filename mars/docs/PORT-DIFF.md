# 相对上游 vLLM 的移植差异（PORT-DIFF）

vLLM-mars 采用**插件 / 覆盖层**架构：mars 专属逻辑隔离在 `vllm_mars/` 插件包内，
`vllm/` 宿主与上游 vLLM 对齐（host wheel 以空设备模式从官方源码构建，GPU 内核由配套
算子库提供，而非 vLLM 自带 `.so`）。本文件记录相对上游的差异，便于复盘与向上游回馈。

## 1. 插件包 `vllm_mars/`（mars 新增）

| 路径 | 职责 |
| --- | --- |
| `vllm_mars/platform.py` | mars/HPCC 平台插件：平台注册、设备探测、能力探针、IR 算子优先级（inductor 感知）、UVA 张量视图 |
| `vllm_mars/patch/` | 运行时 monkey-patch 层，将 vLLM 适配到 mars：`bugfix/`、`enhancement/`、`models/`（逐项审计见 `patch/AUDIT.md`） |
| `vllm_mars/model_executor/` | 模型执行：`kernels/` 与 `layers/`，含 `layers/fused_moe/oracle/` 量化后端选择（fp8 / int8 / int_wna16 / mxfp4 / unquantized） |
| `vllm_mars/models/` | 模型专属适配（qwen3 / qwen3_5 / qwen4_exp / deepseek 等），每模型 `common/`（镜像上游）+ `mars/`（mars 专属） |
| `vllm_mars/_custom_ops.py` | 自定义算子绑定对齐（随上游签名变化维护） |
| `vllm_mars/envs.py` | mars 环境变量 |
| `vllm_mars/registry/` | 线性内核 / 量化配置注册（部分面向 0.35 契约，0.36 下守护跳过待重适配，见 `KNOWN-ISSUES.md`） |
| `vllm_mars/distributed/` | 分布式 / 通信适配（含 `device_communicators/cuda_wrapper.py` 的 HPCC 运行时符号映射） |

## 2. 构建系统改动

- `setup.py`：`fixed_version_scheme` 承载 vllm_mars 版本方案；mars 版本标识遵循发布规范。
- `requirements/common.txt`：依赖对齐（随上游版本更新）。
- **预编译内核模式**（`USE_PRECOMPILED_KERNEL=1`）：vllm_mars wheel 打包 mars 原生内核；
  `torch.ops._C` / `torch.ops._moe_C` 由配套算子库提供。构建与运行时的该设置须一致
  （CUDA-only 构建假设不适用于 Mars）。
- 设备端内核经 cu-bridge 编译链（`nvcc`/`gnu` → `cucc` → `htcc`），见 `mars/ENV.md`。

## 3. 平台守护与绑定重定向

- `is_hpcc()` 平台检测；插件经 vLLM 插件机制（entry points / register hooks）注册。
- patch 系统在运行时重定向算子绑定（如 GDN / sampler / 量化内核），使 mars 实现替换
  上游默认实现，而上游源码保持原样。

## 4. 上游裁剪 / 移除

- 采用插件架构，**不在 `vllm/` 源码内植入 vendor shim**；mars 逻辑集中在 `vllm_mars/`。
- 随上游演进被移除的上游 API（如 `gptq_gemm`、sampler 的 `has_topp_only_rows`）在插件侧
  同步对齐，详见 `KNOWN-ISSUES.md` §5。

## 5. 配套算子库

GPU 内核由配套算子库（`torch.ops._C` / `torch.ops._moe_C`）提供，独立仓库维护
（见 `mars-hpcc-hcoplib` 技能）。0.36 线需其补齐 GDN MTP 核 `enable_pdl` 等签名
（已完成）；compile 路径 vllm_c rotary 的 `rotary_embedding_out` 等待补齐
（见 `KNOWN-ISSUES.md` §2）。