<!-- markdownlint-disable MD001 MD041 -->
<h3 align="center">
vLLM mars Plugin
</h3>

<p align="center">
| <a href="https://www.mars-tech.com/en/"><b>About mars</b></a> | <a href="https://vllm-mars.readthedocs.io/en/latest/"><b>Documentation</b></a> | <a href="https://slack.vllm.ai"><b>#sig-hpcc</b></a> |
</p>

---

*Latest* 🔥

- [2026/12] Released vllm-mars **v0.35.0** — aligned with vLLM *v0.35.0*; adds **Qwen4-35B-A3B** support; full generation e2e verified on real Mars GPU hardware.
- [2026/12] Released vllm-mars **v0.34.0** — aligned with vLLM *v0.34.0*; real-card verified (import probe + generation e2e).
- [2026/12] Re-adapted **v0.32.0** line with the corrected conversion pipeline (source release).
- [2026/11] Released vllm-mars **v0.29.0** — aligned with vLLM *v0.29.0*.

## About

vLLM mars is a hardware plugin that enables vLLM to run on **mars GPUs**. The mars platform provides a CUDA-like backend through [*HPCC*](https://www.mars-tech.com/en/goods/platform.html?cid=4), delivering a near-native CUDA experience on mars hardware via the cu-bridge toolchain (`nvcc`/`gnu` → `cucc` → `htcc`).

It is the recommended approach for supporting the mars backend within the vLLM community.

The plugin is implemented in accordance with the vLLM plugin RFCs:

- [[RFC]: Hardware pluggable](https://github.com/vllm-project/vllm/issues/11162)
- [[RFC]: Enhancing vLLM Plugin Architecture](https://github.com/vllm-project/vllm/issues/19161)

## Source layout

The repository ships the `vllm_mars` plugin package plus the build scaffolding for the
matching vLLM host:

| Path | Role |
| --- | --- |
| `vllm_mars/platform.py` | mars/HPCC platform plugin — platform registration, device detection, capability probes. |
| `vllm_mars/patch/` | runtime monkey-patch layer that adapts vLLM to mars: `bugfix/`, `enhancement/`, `models/` (see `patch/AUDIT.md` for the per-patch audit trail). |
| `vllm_mars/model_executor/` | model execution: `kernels/` and `layers/`, including the `layers/fused_moe/oracle/` quantization-backend selection (fp8 / int8 / int_wna16 / mxfp4 / unquantized). |
| `vllm_mars/models/` | model-specific adaptations. |
| `csrc/` (repo root) | native extensions, built through the cu-bridge toolchain (`cucc` → `htcc`); in production these are replaced by **hcoplib** prebuilt kernels. |
| `vllm_mars/envs.py` | environment-variable definitions (see [Environment variables](#environment-variables)). |
| `vllm_mars/distributed/`, `device_allocator/`, `v1/`, `registry/`, `utils/` | supporting modules (collectives, memory, engine wiring, registries, helpers). |
| `tools/`, `tests/`, `docs/`, `examples/` | tooling, tests, documentation, usage examples. |

## Version branches

| Branch | Aligned vLLM | Status |
| --- | --- | --- |
| `main` | vLLM master | tracks the latest adaptation |
| `v0.35.0-dev` | vLLM v0.35.0 | **current release** — real-card e2e verified |
| `v0.34.0-dev` | vLLM v0.34.0 | real-card verified (probe + generation e2e) |
| `v0.32.0-dev` / `v0.30.0-dev` | vLLM v0.32.0 / v0.30.0 | real-card verified lines |
| `v0.33.0-dev` | vLLM v0.33.0 | historical |
| `0.10.2` | vLLM v0.10.2 | historical |

## Latest support — v0.35.0

Built for the Mars HTHPCC stack; the release wheel ships 3 native extensions (see [Releases](./releases)). Exact SDK/torch build identifiers live in `AGENTS.md` and the Release assets.

- **Qwen4-35B-A3B**: `Qwen4MoeForConditionalGeneration` is registered as an alias of the Qwen4Exp implementation (matching upstream vLLM PR #71659), with `qwen4_moe*` config classes; end-to-end generation verified on a synthesized 4-layer dummy.
- **Full generation e2e** verified on an offline real-card machine (Mars GPU ×2, TP=2) with the real tokenizer: tokenize → attention/MoE (hcoplib + hctlassEx kernels) → sampling → detokenize.

> Production notes: the vLLM 0.35.0 host does not yet provide `tokenizer_mode="qwen4"` (the native Qwen4 segment chat encoder); real-checkpoint serving needs the Qwen4 tiktoken tokenizer assets and model weights.

## Build & compile

### Prerequisites

- Hardware: mars GPU; OS: Linux
- Python 3.12 (conda or venv)
- HPCC SDK (default `/opt/hpcc`) — provides `cucc`/`htcc`, the mars runtime, and the cu-bridge toolchain
- torch `2.13.0+mars` (matches `requirements/build.txt`)
- vLLM host of the same version, built from source (step 4)
- **hcoplib** — the inference operator library providing the `_C`/`_moe_C` kernels (since v0.11.2; production must use hcoplib)

### 1. Environment

```bash
source env.sh   # sets HPCC_PATH, cu-bridge paths, PATH, LD_LIBRARY_PATH
# or export manually:
export HPCC_PATH=/opt/hpcc
export CUCC_PATH="${HPCC_PATH}/tools/cu-bridge"
export PATH="${HPCC_PATH}/htgpu_llvm/bin:${HPCC_PATH}/bin:${CUCC_PATH}/tools:${CUCC_PATH}/bin:$VIRTUAL_ENV/bin:$PATH"
export LD_LIBRARY_PATH="${HPCC_PATH}/lib:${HPCC_PATH}/ompi/lib:${HPCC_PATH}/htgpu_llvm/lib:$LD_LIBRARY_PATH"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
```

### 2. Install hcoplib (operator library)

Install the hcoplib wheel matching your vllm-mars version (from the project's Releases or the mars developer community; the exact wheel name carries the build identifiers and is listed with each Release):

```bash
pip install hcoplib-<version>-cp312-manylinux_.whl
```

### 3. Build and install vllm-mars

```bash
pip install -r requirements/build.txt   # build deps (offline: install torch & deps from local wheels)
pip install . --no-build-isolation      # install the plugin
# or produce a distributable wheel:
python setup.py bdist_wheel             # -> dist/vllm_mars-*.whl
```

> **Compile modes**: by default (`USE_PRECOMPILED_KERNEL=1`) kernels are imported from hcoplib and nothing native is compiled. Set `USE_PRECOMPILED_KERNEL=0` in **both** build and runtime to compile the in-repo `csrc/` extensions with the real cu-bridge toolchain (`cucc` → `htcc`) instead — useful for kernel development; production should always use hcoplib.

### 4. Build the vLLM host (empty device)

> Do **not** install vllm from PYPI: the CUDA build carries many cuda dependencies and kernels that can wrongly trigger runtime errors on the hpcc backend.

```bash
git clone --depth 1 --branch releases/v0.35.0 https://github.com/vllm-project/vllm.git
cd vllm
python tools/use_existing_torch.py
VLLM_TARGET_DEVICE=empty pip install . --no-build-isolation --no-deps
```

### Containerized deployment

vllm mars also supports deployment only with Docker images released by the [mars developer community](https://developer.mars-tech.com/softnova/docker?package_kind=AI&dimension=docker&deliver_type=%E5%88%86%E5%B1%82%E5%8C%85&ai_frame=vllm-mars), which work out of the box.

> Full offline / air-gapped build flow (virtual CUDA toolkit, dependency wheels, nvcc shim, etc.): see `docs/getting_started/installation/` and the build docs in this repository.

## Model quantization

vllm-mars serves quantized checkpoints through the `fused_moe` **oracle** backends
(`vllm_mars/model_executor/layers/fused_moe/oracle/`), which map the vLLM quantization
config onto hcoplib kernels:

| Backend | File | Quantization |
| --- | --- | --- |
| FP8 | `oracle/fp8.py` | FP8 weights/activations (weight-only-A path via `VLLM_MARS_USE_FP8_WO_A`). |
| INT8 | `oracle/int8.py` | INT8 weights, per-token INT8 activations (masked MoE, `VLLM_MARS_MASKED_INT8_MOE`). |
| INT4 / W4A16 | `oracle/int_wna16.py` | INT4 weight-only quantization. |
| MXFP4 | `oracle/mxfp4.py` | MX floating-point FP4. |
| Unquantized | `oracle/unquantized.py` | BF16/FP16 baseline. |

Selection is driven by the model's quantization config; mars-specific paths are tuned by
the `VLLM_MARS_*` environment variables (see the table below — `VLLM_MARS_USE_FP8_WO_A`,
`VLLM_MARS_MASKED_INT8_MOE`, `VLLM_MARS_SOURCE_PACKED_MOE`, `VLLM_MARS_NATIVE_MASKED_ACT`).
Quantization kernels are provided by **hcoplib** — no local quant-kernel compilation is
required. Serve a quantized checkpoint exactly as upstream vLLM (pass the quantization
config / point `--model` at the quantized weights); the oracle picks the mars backend.

## Test & verification

Verification is layered; each released line is checked on real mars GPU hardware:

1. **Import probe** — platform detection + full import chain (`vllm`, `vllm_mars`, kernels, CLI). A 12-step probe (S0–S11) asserts the **Hpcc** platform is reported and the entrypoints load.
2. **Generation e2e** — `vllm serve` with a dummy or real checkpoint: tokenize → attention/MoE → sampling → detokenize. Real-card runs use TP=2 on two GPUs.
3. **Model-level regression** (per line, as applicable) — quantization accuracy, MoE paths, speculative decoding, etc.

```bash
# minimal smoke test
python -c "import vllm, vllm_mars; print(vllm.__version__, vllm_mars.__version__)"
vllm serve <dummy-model-dir> --load-format dummy --tokenizer-mode hf ...   # see tools/models/*/run_serve.sh
```

> Diffusion / multimodal (Omni) model deployment and API-level testing are documented in the
> **vllm-omni-mars** README (Qwen-Image, MiniMax-H3-Image, single/dual-card profiles).

## Environment variables

### Runtime

| Variable | Default | Description |
| --- | --- | --- |
| `HPCC_VLLM_ENABLE_HCTLASS_FUSED_MOE` | `1` | Enable hctlass fused MoE kernels. |
| `VLLM_MARS_OPTIMIZED_DP_ALL2ALL` | `1` | Enable combined allreduce all2all (optimized DP path). |
| `VLLM_MARS_ENABLE_FA_SPLIT_FORWARD` | `1` | Split flash-attention forward into prefill/decode for better decode latency and memory usage. |
| `VLLM_MARS_USE_FP8_WO_A` | `1` | Use the FP8 weight-only-A quantization path. |
| `VLLM_MARS_USE_QUANT_MAIN_PROJ` | `1` | Use the default quant config for main_proj. |
| `VLLM_MARS_USE_SGL_FUSED_MOE_GROUPED_TOPK` | `0` | Enable SGL fused-MoE grouped top-k ops (DeepSeek/Kimi models). |
| `VLLM_MARS_USE_FLASHINFER_SAMPLER` | `0` | Use the upstream FlashInfer top-k/top-p sampler (falls back to `VLLM_USE_FLASHINFER_SAMPLER`). |
| `VLLM_MARS_DISABLE_ASYNC_OUTPUT` | `1` | Disable the MRV2 async output copy stream (output copies run on the main stream). |
| `VLLM_MARS_ENABLE_MRV2_HWQ_BALANCING` | `0` | Opt in to HPCC queue balancing with MRV2 async output. |
| `VLLM_MARS_MASKED_INT8_MOE` | `1` | Masked MoE with per-token INT8 activations (INT8/INT4 weights). |
| `VLLM_MARS_SOURCE_PACKED_MOE` | `0` | Source-ranked fused norm/quant/pack transport (legacy alias: `VLLM_MARS_W4A8_SOURCE_PACKED_MOE`). |
| `VLLM_MARS_NATIVE_MASKED_ACT` | `0` | Use hcoplib's native fused activation/quant/pack kernel when available. |
| `VLLM_MARS_MOONCAKE_EARLY_READY` | `1` | Notify Mooncake P workers as soon as a request is ready to send. |

### Model and path tuning

Read directly from the environment (defaults in parentheses): `VLLM_MARS_QSA_OPTIMIZED` (1),
`VLLM_MARS_QSA_TRITON_TOPK` (1), `VLLM_MARS_QSA_SCORE_EARLY_EXIT` (1),
`VLLM_MARS_DEEPEP_LL_FIXED_EXPERT_GEOMETRY` (0),
`VLLM_MARS_DEEPEP_LL_BUFFER_MAX_TOKENS` (0), `VLLM_MARS_DEEPEP_LL_BUFFER_MAX_EXPERTS`,
`VLLM_MARS_SPARSE_MLA_INDEX_GROUP_USE_MAIN_STREAM` (1),
`VLLM_MARS_EPLB_EXPORT_PATH` / `VLLM_MARS_EPLB_EXPORT_STEPS` / `VLLM_MARS_EPLB_IMPORT_PATH`.

### Build and debug

`USE_PRECOMPILED_KERNEL` (default `1` — kernels are imported from hcoplib; set to `0`
to build the in-repo csrc extensions), `MAX_JOBS`, `NVCC_THREADS`, `CMAKE_BUILD_TYPE`,
`VERBOSE`, `CUDA_HOME`, `VLLM_HCCL_SO_PATH`, `LD_LIBRARY_PATH`, `VLLM_TARGET_DEVICE`;
debug: `USE_VLLM_TRITON_EXPERT` (`0` — use vLLM's fused_moe instead of the hpcc one,
for comparison).

## Release

- **Branches**: `main` tracks the latest aligned vLLM state; `vX.Y.Z-dev` branches are cut
  after each vLLM release (e.g. `v0.35.0-dev` for vLLM v0.35.0).
- **Tags & releases**: GitHub Releases tagged `vX.Y.Z` mark verified, packaged states. The
  release title carries the mars build identity as `vX.Y.Z+g<sha7>`.
- **Wheel naming**: `vllm_mars-<version>+g<sha7>.hpcc<SDK>.torch<torch>-cp312-linux_x86_64.whl`
  — the local segment encodes the source commit and the build environment (HPCC SDK + torch),
  so wheels from different SDK/torch combinations are distinguishable.
- **Assets**: each release attaches the plugin wheel and the matching vLLM host wheel
  (empty-device build). Release notes state the dependency versions (hcoplib, transformers range).
- **hcoplib**: the operator library is versioned separately (tag `0.4.17` = the kernels build
  used by the current lines); future hcoplib updates carry an `rc` + timestamp suffix.

For more details, please check the [Quickstart Guide](https://vllm-mars.readthedocs.io/en/latest/getting_started/quickstart.html).

## License

Apache License 2.0, as found in the [LICENSE](./LICENSE) file.