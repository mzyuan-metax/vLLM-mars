# vLLM-mars 部署验证提示词

复制以下提示词给 AI agent（约束与完整说明见本文件底部；根 README「提示词」节为精简版）：

```text
在 Mars HTHPCC 真机环境安装并验证 vLLM-mars，按序执行、每步报告结果、失败即止：
1. 检测运行环境：Mars GPU 驱动与 HTHPCC SDK 在位（ht-smi 可见设备；SDK 目录存在）；
2. 获取源码：git clone 本仓库对应分支（main 或 vX.Y.Z-dev）；
3. 安装依赖：Python 3.12 环境，按 mars/requirements.txt 离线安装（torch / vllm host / hcoplib）；
4. 构建安装：pip install -r requirements/build.txt && pip install . --no-build-isolation
   （默认 USE_PRECOMPILED_KERNEL=1，内核来自 hcoplib，不编译本地 csrc）；
5. 运行验证：bash mars/tests/run_all.sh（导入探针 + 平台探测 + 注册核验）；
6. 运行 Demo 并验证：vllm serve <模型路径> --tensor-parallel-size <N>，
   curl /v1/chat/completions 完成一次生成（见 mars/QUICK_START.md）。
```

## 约束

- 全程离线：不访问 PyPI / HuggingFace（`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`）；
  依赖从本地 wheelhouse 安装（`pip install --no-index --find-links <dir>`）。
- 不从 PYPI 安装 vllm（CUDA 构建会在 hpcc 后端误触发运行时错误）；vllm host 以
  `VLLM_TARGET_DEVICE=empty` 从源码构建（见 mars/QUICK_START.md）。
- GPU 资源闭环：测试结束释放显存（ht-smi Process 段无遗留进程）；禁 pkill 模式匹配。
- 验证门禁顺序：导入探针 → 生成 e2e →（可选）性能矩阵（mars/benchmarks/）。
