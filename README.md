# vLLM-mars

[中文版](README_CN.md)

## 1. Overview

vLLM-mars is a hardware plugin for vLLM on the **Mars HTHPCC** platform: the `vllm_mars`
plugin package plus a runtime patch layer let vLLM run on Mars GPUs. The platform provides
a CUDA-compatible backend through the cu-bridge toolchain (`nvcc`/`gnu` → `cucc` → `htcc`);
production-path GPU kernels come from the companion operator library
[hcoplib](https://github.com/mzyuan-metax/hcoplib) (`USE_PRECOMPILED_KERNEL=1` — no local
native extensions are compiled by default).

> Upstream source: [vllm-project/vllm](https://github.com/vllm-project/vllm) (Apache-2.0).
> The plugin follows the vLLM hardware plugin RFC ([hardware pluggable](https://github.com/vllm-project/vllm/issues/11162),
> [plugin architecture](https://github.com/vllm-project/vllm/issues/19161)).

### Versions

| Branch | Upstream version | Status | Highlights |
|---|---|---|---|
| `main` | vLLM v0.36.0 | Latest ported version line (upshifted from `v0.36.0-dev`, 2026-12-31); released (tag `v0.36.0` + Release + wheels); real-card verified (e2e + perf matrix 360/360 cells archived) | 0.35→0.36 three-way merge; MTP native rejection sampling; Qwen4-35B-A3B fixes; bench serve client exit patch |
| `v0.36.0-dev` | vLLM v0.36.0 | Released (tag `v0.36.0` + Release + wheels); performance matrix 360/360 cells archived | 0.35→0.36 three-way merge; MTP native rejection sampling; Qwen4-35B-A3B fixes |
| `v0.35.0-dev` | vLLM v0.35.0 | Real-card e2e verified | Added Qwen4-35B-A3B support |
| `v0.34.0-dev` | vLLM v0.34.0 | Real-card verification (probes + generation e2e) | |
| `v0.33.0-dev` | vLLM v0.33.0 | Historical version line | |
| `v0.32.0-dev` / `v0.30.0-dev` | vLLM v0.32.0 / v0.30.0 | Real-card verified version lines | |
| `0.10.2` | vLLM v0.10.2 | Historical version line | |

> Version lines and release identifiers (incl. SDK version) live in [AGENTS.md](AGENTS.md)
> and tags; this section records upstream versions only.

## 2. Features

**Supported**:

- Mars HTHPCC platform plugin: platform registration and detection (`is_hpcc`), device
  capability queries, HCCL collective mapping.
- High-performance path: `torch.compile` + CUDA graphs load and capture correctly.
- MTP speculative decoding: native rejection sampling since 0.36 (built-in MTP heads of
  Qwen3.5 / Qwen3.8 / Qwen4-35B-A3B).
- Tensor parallelism: TP=1 / TP=2 (multi-card); DP/all2all optimization paths.
- Quantization backends (`fused_moe` oracle, kernels from hcoplib): FP8 weight-only-A,
  INT8 (per-token activations, masked MoE), INT4/W4A16, MXFP4, unquantized BF16/FP16;
  W8A8 checkpoint serving.
- Model adaptations: Qwen3 family (incl. 32B dense and w8a8 variants), Qwen3.5 (VLM+MTP),
  Qwen3.8 (VLM+MTP), Qwen4-35B-A3B (Qwen4Exp/Qwen4Moe production-name alias + `qwen4_moe*`
  config classes), DeepSeek-V4/V4.1, GLM-5-Next, etc. (per-model real-card verification
  status in [mars/reports/](mars/reports/)).
- Multimodal: VLM models served through this plugin; diffusion/Omni model deployment see
  [vllm-omni-mars](https://github.com/mzyuan-metax/vllm-omni-mars).
- Mooncake KV cache integration (early-ready notification optimization).

**Not supported / known limitations** (itemized list with reasons in
[mars/docs/KNOWN-ISSUES.md](mars/docs/KNOWN-ISSUES.md)):

- Quantized linear kernels pending re-adaptation: exllama, int8-scaled_mm,
  fp8-block-scaled_mm (0.36 framework changes; guarded and skipped).
- FP8/FP4 capabilities are hardware-gated on this platform; the rotary native IR out
  variant under `torch.compile` awaits the companion operator library.
- Do not install the vllm host from PyPI (CUDA builds mis-trigger runtime errors on the
  hpcc backend); build the host from source in empty-device mode.

## 3. Capabilities

- **Plugin loading**: vLLM `platform_plugins` entry-point registers the Hpcc platform;
  import completes platform detection and kernel binding.
- **Runtime patch layer** (`vllm_mars/patch/`): bugfix / enhancement / models monkey
  patches, itemized audit in `patch/AUDIT.md`; vLLM host sources are not modified.
- **Quantization oracle** (`vllm_mars/model_executor/layers/fused_moe/oracle/`): selects
  the mars backend automatically per model quantization config (fp8 / int8 / int_wna16 /
  mxfp4 / unquantized); tunable via `VLLM_MARS_*` environment variables.
- **Model adaptation layer** (`vllm_mars/models/`): mars-specific implementations such as
  Qwen4Exp hyper-connections/QSA sparse attention, DeepSeek V4 series, GLM-5-Next, with
  Triton/hctlass kernel routing.
- **Serving interface**: `vllm serve` OpenAI-compatible endpoints (`/v1/completions`,
  `/v1/chat/completions`, etc.) identical to upstream.

**Test coverage** (real-machine Mars GPUs; full lists in [mars/reports/](mars/reports/)):

| Coverage category | Coverage | List |
|---|---|---|
| Function API (platform plugin registration surface) | 1/1 (100%) | [api-coverage.md](mars/reports/api-coverage.md) |
| Service API endpoints | 2/2 (100%, multimodal endpoint 224×224 matrix fully covered) | [service-api-coverage.md](mars/reports/service-api-coverage.md) |

## 4. Prompt

Copy the following prompt to an AI agent (full version and constraints in
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Install and verify vLLM-mars on a Mars HTHPCC real machine; execute in order, report
each step's result, and stop on failure:
1. Detect the runtime environment: Mars GPU driver and HTHPCC SDK in place (ht-smi shows devices);
2. Fetch sources: git clone the corresponding branch of this repository (main or vX.Y.Z-dev);
3. Install dependencies: Python 3.12 environment, offline install per mars/requirements.txt;
4. Build and install: pip install -r requirements/build.txt && pip install . --no-build-isolation;
5. Run verification: bash mars/tests/run_all.sh (import probes + platform detection + registration check);
6. Run the demo and verify: vllm serve <model_dir>, curl /v1/chat/completions for one generation.
```

## 5. Build

```bash
source env.sh                                # HPCC_PATH / cu-bridge / PATH / LD_LIBRARY_PATH
pip install -r requirements/build.txt        # build deps (offline: install from local wheels)
pip install . --no-build-isolation           # install the vllm-mars plugin
# or produce a distribution wheel:
python setup.py bdist_wheel                  # -> dist/vllm_mars-*.whl
```

vLLM host (empty-device mode; do NOT install from PyPI):

```bash
git clone --depth 1 --branch v0.36.0 https://github.com/vllm-project/vllm.git
cd vllm && python tools/use_existing_torch.py
VLLM_TARGET_DEVICE=empty pip install . --no-build-isolation --no-deps
```

> Detailed build steps, offline/air-gapped flows and caveats:
> [mars/QUICK_START.md](mars/QUICK_START.md); dependencies in section 8.

## 6. Verification

```bash
bash mars/tests/run_all.sh                   # import probes + platform detection + registration check (real card)
MODEL=<model_dir> bash mars/tests/run_all.sh # generation e2e (add SPEC_TOKENS=2 to verify MTP)
```

> Detailed verification conditions and usage: [mars/QUICK_START.md](mars/QUICK_START.md);
> itemized lists in [mars/docs/](mars/docs/).

## 7. Running (Demo)

```bash
vllm serve <model_dir> --tensor-parallel-size 2 --max-model-len 8192
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "<model_dir>", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32}'
```

> Detailed running notes (quantized models, MTP, multi-card, offline environments):
> [mars/QUICK_START.md](mars/QUICK_START.md); serve script examples in `tools/models/*/run_serve.sh`.

## 8. Requirements

**Hardware**: Mars GPUs (TP=2 serving of 30B+ models needs 2 cards; memory scales with model size).

**Software floor**: HTHPCC SDK ≥ 3.10 (minimum version constraint; exact build version in
[AGENTS.md](AGENTS.md)); Linux + Python 3.12.

**Key dependencies** (full exact versions in the dependency file; install via
`mars/scripts/install_deps.sh`):

| Dependency | Version | Notes |
|---|---|---|
| torch | 2.13.0 | Deep learning framework (mars build; see dependency file) |
| [hcoplib](https://github.com/mzyuan-metax/hcoplib) | 0.4.18 | Inference operator library (`_C`/`_moe_C` kernels) |
| vllm (host) | 0.36.0 | Empty-device-mode source build |
| transformers | 5.x | Model definitions and tokenizer |

> The SDK version appears only as a floor constraint; exact build identifiers live in the
> dependency file and Release attachments. Dependency file:
> [mars/requirements.txt](mars/requirements.txt).

## 9. Release Status

Each version is released as a tag (`vX.Y.Z`); prebuilt plugin wheels and the companion
host wheel are attached — see the [Releases](../../releases) page. Wheel naming
`vllm_mars-<version>+hpcc<SDK>.torch<torch>-cp312-linux_x86_64.whl` (local segment encodes
the build environment). License and citation: see [LICENSE](LICENSE) (Apache-2.0); upstream
vLLM citation format in its repository.

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.