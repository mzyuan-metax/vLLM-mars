# mars/tests/ — 可复现真卡验证

vLLM-mars 的真卡验证代码（一键可复现）。覆盖：平台探测、生成 e2e、MTP 投机解码。
逐项支持 / 不支持清单与覆盖率见 `mars/reports/` 与 `mars/docs/`；环境口径见 `mars/ENV.md`。

## 文件

| 文件 | 用途 |
| --- | --- |
| `run_all.sh` | 一键 runner：导出环境 → 平台探测 → 生成（+ MTP）冒烟 |
| `smoke_gen.py` | 生成 / MTP 冒烟（`MODEL` 参数化；`SPEC_TOKENS>0` 时加跑 MTP 路径） |

## 用法

```bash
# 生成 e2e（单卡）
MODEL=/path/to/model CUDA_VISIBLE_DEVICES=0 bash run_all.sh

# 生成 + MTP 投机解码（内置 MTP 的模型，如 Qwen3.5 / Qwen4 系列）
MODEL=/path/to/mtp_model SPEC_TOKENS=2 bash run_all.sh
```

可覆盖环境变量：`VENV`（默认 `$HOME/omni035-venv`）、`HPCC_PATH`（默认 `/opt/hpcc`）、
`CUDA_VISIBLE_DEVICES`（默认 `0`）、`SPEC_TOKENS`（默认 `0`）。

## 运行条件

- 离线 Mars HTHPCC 真卡机；环境（SDK / toolchain / 变量 / 离线依赖）见 `mars/ENV.md`。
- `MODEL` 指向本地模型目录（离线环境不访问公网）。
- 遵循真机 GPU「部署 → 占用 → 测试 → 释放」闭环：测试结束按 PID 精确释放进程并复核
  显存归零；禁止 `pkill -f` 模式匹配。

## 判读

- 平台探测输出 `IS_HPCC: True` 与设备名 → 平台插件注册生效。
- `GEN_SMOKE_OK` / `MTP_SMOKE_OK` + 连贯生成文本 → 生成 / MTP 路径正常。
- 冒烟脚本带 `if __name__ == "__main__":` 守卫（vLLM 多进程 spawn 会重导入主模块）。