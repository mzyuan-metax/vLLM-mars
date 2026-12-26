# mars/benchmarks/ — 性能基准脚本

vLLM-mars 真机性能基准工具。原始结果数据（逐 run JSON）由基准脚本落盘到结果目录，
汇总后形成 `mars/PERF.md` 台账与测试报告。

## 脚本

| 脚本 | 用途 |
| --- | --- |
| `perf_matrix_036.sh` | 性能矩阵 harness：逐 (模型, 张量并行度) 启动 `vllm serve`，扫描 (输入/输出长度 × 并发) 组合，逐 run 以 `vllm bench serve --save-result` 落盘 JSON。断点续跑（`.done` marker 跳过已完成）；以结果 JSON 出现为完成信号、随后清理残留 bench 进程（规避 HPCC 上 bench 退出挂起）。 |
| `aggr_perf.py` | 结果聚合：递归收集结果目录下的 `*.json`，从目录 / 文件名解析 cell 元数据（model / tp / io / concurrency / mode），提取 vLLM bench 指标，输出 CSV + markdown 汇总表。用法：`python aggr_perf.py <results_dir> [out_prefix]`。 |

## 配置口径

- `perf_matrix_036.sh` 顶部的 `MODELS` / `IO_PAIRS` / `CONCURRENCY` / `GPU_MEM_UTIL`
  与模型路径按真机环境配置；`$VENV`（Python 虚拟环境）、`$RESULTS`（结果目录）、
  `$HPCC_PATH`（SDK 根）经环境变量注入。
- 运行前导出 `mars/ENV.md` 所列环境变量；遵循真机「部署 → 占用 → 测试 → 释放」GPU
  闭环纪律（测试结束按 PID 精确释放，复核显存归零；禁止 `pkill -f`）。
- 多模态基准用 `--dataset-name random-mm` + `--random-mm-bucket-config` 指定图像尺寸
  （如 224×224：`'{(224, 224, 1): 1.0}'`）。

## 指标口径

`vllm bench serve` 指标：request/output throughput、TTFT、TPOT、E2E 延迟（含分位数）、
输入 / 输出 token 数。性能对照口径与优化台账见 `mars/PERF.md`（待矩阵数据齐备后建立）。