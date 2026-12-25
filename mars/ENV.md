# 离线真机环境快照

vLLM-mars 的编译与真卡验证在离线的 Mars HTHPCC 真机上进行。本文件记录环境口径，
供编译复现对照；不含内网地址、凭据或 SSH 口令。

## 硬件

- **Mars GPU**（htcore 架构），单卡 64GB 显存；多卡机时按 `--tensor-parallel-size`
  或 `CUDA_VISIBLE_DEVICES` 分配。
- 主机：多核 x86_64 Linux（编译为 CPU 密集，建议限核 + 降低优先级，避免影响同机
  其他工作线）。

## 软件栈

| 组件 | 口径 |
| --- | --- |
| HTHPCC SDK | 安装于 `/opt/hpcc`（版本以构建环境 `Version.txt` 为准；本线对齐 SDK 3.10.x） |
| 编译器包装 | cu-bridge：`nvcc`/`gnu` → `cucc` → `htcc`，位于 `$HPCC_PATH/tools/cu-bridge` |
| CMake | `cmake_hpcc`（htcc 工具链），非上游裸 `cmake` |
| Python | conda py312 + venv（隔离依赖） |
| 算子库 | 配套算子库提供 `torch.ops._C` / `torch.ops._moe_C`（见 `mars-hpcc-hcoplib`） |

## 环境变量

构建与运行前需导出（路径按实际安装位置调整）：

```bash
export HPCC_PATH=/opt/hpcc
export CUCC_PATH=$HPCC_PATH/tools/cu-bridge
export CUDA_PATH=$CUCC_PATH            # cu-bridge 提供的 CUDA 兼容视图
export PATH=$CUDA_PATH/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$CUCC_PATH/tools:$CUCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/ompi/lib:$HPCC_PATH/htgpu_llvm/lib:$LD_LIBRARY_PATH
```

要点：

- `HPCC_PATH` 是 torch `cpp_extension` 与算子库定位运行时 / 头文件的根；缺失会导致
  导入期崩溃。
- 运行期 `LD_LIBRARY_PATH` 需包含 `ompi/lib`（MPI 运行时）与 `htgpu_llvm/lib`。
- 真机为离线环境：依赖安装走本地 wheelhouse（`pip install --no-index
  --find-links <wheelhouse>`），不访问公网包索引。

## 依赖安装来源

- 离线 wheelhouse：预先在联网环境收集 wheel，真机以 `--no-index --find-links` 安装。
- 关键依赖（torch、transformers、算子库等）的精确版本以 `mars/requirements.txt`
  或 `DEPS.md` 为单一事实源；安装脚本见 `mars/scripts/install_deps.sh`（离线感知）。

## 构建口径

- 设备端内核经 cu-bridge 编译链（`nvcc`/`gnu` → `cucc` → `htcc`）；预编译内核模式
  下算子由配套算子库提供，构建与运行时的 `USE_PRECOMPILED_KERNEL` 设置须保持一致。
- 构建 / 运行 / 真卡验证的完整步骤见 `mars/QUICK_START.md`；项目约束与踩坑见根
  `AGENTS.md`。