"""vllm-mars 镜像生成 e2e（0.36 线门禁）。

模型/并行度/MTP 经环境变量注入，宿主侧 docker run 传参：
  E2E_MODEL   模型路径（容器内，如 /mnt/data1/models/Qwen3.8-27B）
  E2E_TP      tensor_parallel_size（默认 1）
  E2E_MTP     1=启用 MTP 投机解码（num_speculative_tokens=2，默认 1）
  E2E_MEM     gpu_memory_utilization（默认 0.90）
  E2E_MAXLEN  max_model_len（默认 8192）
  E2E_SEQS    max_num_seqs（可选，Qwen3.8-27B tp1 需 24）

生成 e2e 只验证链路（连贯输出 + GEN_E2E_OK）；性能对比用
`vllm bench serve`（命令见 README.md 验证门禁节，与 mars/benchmarks
results_036 基线同配置）。
"""

import os

from vllm import LLM, SamplingParams


def main():
    model = os.environ["E2E_MODEL"]
    tp = int(os.environ.get("E2E_TP", "1"))
    mtp = os.environ.get("E2E_MTP", "1") == "1"
    kwargs = dict(
        model=model,
        tensor_parallel_size=tp,
        trust_remote_code=True,
        gpu_memory_utilization=float(os.environ.get("E2E_MEM", "0.90")),
        max_model_len=int(os.environ.get("E2E_MAXLEN", "8192")),
        seed=0,
    )
    seqs = os.environ.get("E2E_SEQS")
    if seqs:
        kwargs["max_num_seqs"] = int(seqs)
    if mtp:
        # LLM() Python API 收 dict（CLI 才用 JSON 字符串）
        kwargs["speculative_config"] = {"method": "mtp", "num_speculative_tokens": 2}
    llm = LLM(**kwargs)
    outs = llm.generate(
        ["用一句话解释相对论。", "Hello, world!"],
        SamplingParams(max_tokens=48, temperature=0.0),
    )
    for o in outs:
        print("OUT:", o.outputs[0].text[:200].replace("\n", " "))
    print("GEN_E2E_OK")


if __name__ == "__main__":
    main()