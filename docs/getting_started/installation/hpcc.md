# Installation

!!! warning "Breaking Change Notice"
    After v0.11.2, vLLM-mars moved its `_C` and `_moe_C` kernel into a separate package named `hcoplib`.

    hcoplib is open-sourced at [mars-hcoplib](https://github.com/mars-HPCC/hcoplib) and would maintain its own release cycle. vllm-mars's release rely on its corresponding version of hcoplib. Check it at the [Release Page](../quickstart.md#releases).

    Though the *csrc* folder is still kept in this repo for development convenience, and there is no guarantee that the code is always in sync with hcoplib. Not only the performance but also the correctness may differ from hcoplib. 

    To build and use the vllm-mars csrc , you need to set: 

    ```bash    
    export USE_PRECOMPILED_KERNEL=0
    ```
    
    in both *build* and *runtime* environment variables.
    
    **Please always use hcoplib for production usage.**

## Requirements

- OS: Linux
- Python: 3.10 -- 3.12
- Hardware: mars C-series
- SDK: HPCC-SDK

## Build from source

### Prepare environment

```bash
# setup HPCC path
export HPCC_PATH="/opt/hpcc"

# cu-bridge
export CUCC_PATH="${HPCC_PATH}/tools/cu-bridge"
export CUDA_PATH="${HOME}/cu-bridge/CUDA_DIR"
export CUCC_CMAKE_ENTRY=2

# update PATH
export PATH=${HPCC_PATH}/htgpu_llvm/bin:${HPCC_PATH}/bin:${CUCC_PATH}/tools:${CUCC_PATH}/bin:${PATH}
export LD_LIBRARY_PATH=${HPCC_PATH}/lib:${HPCC_PATH}/ompi/lib:${HPCC_PATH}/htgpu_llvm/lib:${LD_LIBRARY_PATH}
```

=== "PIP"
    --8<-- "docs/getting_started/installation/pip.inc.md:prepare-env"
=== "UV"
    --8<-- "docs/getting_started/installation/uv.inc.md:prepare-env"

### Build vllm-mars plugin

Clone vllm-mars project:

```bash
git clone https://github.com/mars-HPCC/vLLM-mars
cd vLLM-mars
```

Build the plugin:

=== "PIP"
    --8<-- "docs/getting_started/installation/pip.inc.md:build-vllm-mars"
=== "UV"
    --8<-- "docs/getting_started/installation/uv.inc.md:build-vllm-mars"

### Build vllm

!!! warning

    It's ***not recommended*** to install vllm directly from PYPI with:

    ```
    uv pip install vllm==X.Y.Z
    ```

    This would install a *cuda-build* vllm which carried a lot of cuda-related dependencies and kernel files together with internal vllm_flash_attn and triton_kernels, which may wrongly cause runtime errors on some checking. (E.g. Some pre-conditions that should **only** be detected on `cuda` may also passed to `hpcc` backend by mistake in this kind of vllm.)

Clone vllm project:

```bash
git clone  --depth 1 --branch releases/v0.32.0 https://github.com/vllm-project/vllm 
cd vllm
```

Build with *empty device*:

=== "PIP"
    --8<-- "docs/getting_started/installation/pip.inc.md:build-vllm"
=== "UV"
    --8<-- "docs/getting_started/installation/uv.inc.md:build-vllm"

### Post build (Significant)

=== "PIP"
    --8<-- "docs/getting_started/installation/pip.inc.md:post-build"
=== "UV"
    --8<-- "docs/getting_started/installation/uv.inc.md:post-build"
