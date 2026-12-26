# SPDX-License-Identifier: Apache-2.0
"""vLLM-mars 真卡生成 / MTP 冒烟（可复现）。

用法（环境变量参数化）：
    MODEL=<model_dir> [SPEC_TOKENS=<n>] python smoke_gen.py

- 设 MODEL：加载模型并跑一条生成（temperature=0）。
- 设 SPEC_TOKENS>0：额外以 MTP 投机解码（method=mtp）加载并生成，验证 MTP 路径。
- 依赖与运行条件见 mars/ENV.md 与 mars/tests/README.md；遵循真机 GPU 释放闭环。
"""
import os
import sys


def main():
    from vllm import LLM, SamplingParams

    model = os.environ.get("MODEL")
    if not model:
        raise SystemExit("MODEL=<model_dir> is required")
    sp = SamplingParams(max_tokens=32, temperature=0.0)
    prompt = ["The capital of France is"]

    print("=== generation smoke ===", flush=True)
    llm = LLM(model=model, max_model_len=2048,
              gpu_memory_utilization=0.4, seed=0)
    for o in llm.generate(prompt, sp):
        print("GEN:", repr(o.outputs[0].text), flush=True)
    print("GEN_SMOKE_OK", flush=True)
    del llm

    spec_tokens = int(os.environ.get("SPEC_TOKENS", "0") or "0")
    if spec_tokens > 0:
        print(f"=== MTP smoke (num_speculative_tokens={spec_tokens}) ===",
              flush=True)
        llm = LLM(model=model, max_model_len=2048,
                  gpu_memory_utilization=0.5, seed=0,
                  speculative_config={"method": "mtp",
                                      "num_speculative_tokens": spec_tokens})
        for o in llm.generate(prompt, sp):
            print("MTP_GEN:", repr(o.outputs[0].text), flush=True)
        print("MTP_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()