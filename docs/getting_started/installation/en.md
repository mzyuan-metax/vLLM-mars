# Installation

[中文](/getting_started/installation/zh.md){ .md-button }

## Build from source

!!! warning "Breaking Change Notice"
    After v0.11.2, vLLM-mars moved its `_C` and `_moe_C` kernel into a separate package named `hcoplib`.

    hcoplib is open-sourced at [mars-hcoplib](https://github.com/mars-HPCC/hcoplib) and would maintain its own release cycle. vllm-mars's release rely on its corresponding version of hcoplib. Check it at the [Release Page](../quickstart/en.md#releases).

    Though the *csrc* folder is still kept in this repo for development convenience, and there is no guarantee that the code is always in sync with hcoplib. Not only the performance but also the correctness may differ from hcoplib. 

    To build and use the vllm-mars csrc , you need to set: 

    ```bash    
    export USE_PRECOMPILED_KERNEL=0
    ```
    
    in both *build* and *runtime* environment variables.
    
    **Please always use hcoplib for production usage.**

### Requirements

- OS: Linux
- Python: 3.10 -- 3.12
- Hardware: mars C-series
- SDK: HPCC-SDK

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

## Install the Release Wheel

vLLM-mars also ships released wheels that can be installed directly with pip.

### Requirements

- OS: Linux
- Python: 3.10 or 3.12
- Hardware: mars C-series
- SDK: HPCC-SDK

### Find a version

List the available vllm-mars versions from the mars package repository:

```bash
pip index versions vllm-mars -i https://repos.mars-tech.com/r/hpcc-pypi/simple --trusted-host repos.mars-tech.com
```

This example installs `0.28.0+g666b8f.d20260929.hpcc3.8.2.401.torch2.10.0`, which corresponds to plugin v0.28.0.

### Install version-specific dependencies

The wheels are tightly coupled to specific PyTorch / HPCC versions. Depending on the plugin version, PyTorch and hcoplib must either be installed manually **before** installing vllm, or they are pulled in automatically when vllm-mars is installed. The HPCC and hcoplib versions per plugin version are listed in the [releases table](../quickstart/en.md#releases). Choose your version below:

=== "v0.22.0 – v0.24.0"

    PyTorch and hcoplib must be installed manually **before** installing vllm.

    **1. Install PyTorch from the offline hpcc-pytorch package**

    The offline package name follows the format `hpcc-pytorch{torch_version}-py{310|312}-{hpcc version}-{architecture}.tar.xz`. To build the search string:

    1. PyTorch version: since v0.22.0, vllm-mars uses torch 2.10, so use `2.10`.
    2. Python version: `3.10` or `3.12` (e.g. `py312`).
    3. HPCC version: read it from the [releases table](../quickstart/en.md#releases) and take the first three fields. For example, v0.23.0 maps to `hpcc3.8.0.x`, so use `3.8.0`.

    For example, the v0.23.0 / Python 3.12 search string is `hpcc-pytorch2.10-py312-3.8.0`. Search it at the [mars software center](https://developer.mars-tech.com/softnova/search?package_name=hpcc-pytorch2.10-py312-3.8.0) and download the archive matching your architecture (`x86_64` or `aarch64`). Extract it and install all contained wheels (apex, torchaudio, torchvision, etc.):

    ```bash
    tar -xf hpcc-pytorch2.10-py312-3.8.0-*.tar.xz
    pip install *.whl
    ```

    **2. Install hcoplib**

    List the available versions:

    ```bash
    pip index versions hcoplib -i https://repos.mars-tech.com/r/hpcc-pypi/simple --trusted-host repos.mars-tech.com
    ```

    The wheel version format is `{hcoplib_version}+hpcc{hpcc version}.torch{torch version}`. Both numbers come from the [releases table](../quickstart/en.md#releases). For example, for v0.23.0: `0.4.8+hpcc3.8.0.25.torch2.10`:

    ```bash
    pip install hcoplib==0.4.8+hpcc3.8.0.25.torch2.10 \
        -i https://repos.mars-tech.com/r/hpcc-pypi/simple \
        --extra-index-url https://pypi.org/simple \
        --trusted-host repos.mars-tech.com
    ```

=== "v0.25.0 – v0.27.0"

    PyTorch must still be installed manually from the offline hpcc-pytorch package (see the v0.22.0 – v0.24.0 tab above).

    hcoplib does **not** need to be installed separately anymore: it is pulled in automatically when vllm-mars is installed with pip.

=== "v0.28.0 and newer"

    Nothing to install manually: PyTorch, hcoplib, and the other dependencies are pulled in automatically when vllm-mars is installed.

    Verify the pulled-in versions after the wheel install — see the note under [Install vllm-mars](#install-vllm-mars).

### Install vllm

Install the matching upstream vllm version first. The `--no-deps` flag is required: the vllm-mars wheel resolves the HPCC-compatible dependencies later.

```bash
pip install vllm==0.28.0 --no-deps
```

### Install vllm-mars

Then install the plugin wheel:

```bash
pip install vllm-mars==0.28.0+g666b8f.d20260929.hpcc3.8.2.401.torch2.10.0 \
    -i https://repos.mars-tech.com/r/hpcc-pypi/simple \
    --extra-index-url https://pypi.org/simple \
    --trusted-host repos.mars-tech.com
```

!!! note "v0.28.0 and newer: verify the pulled-in dependency versions"

    For v0.28.0 and newer, the install command above also pulls in PyTorch, hcoplib, and the other dependencies. Some of them may resolve to wrong versions, i.e. their version strings lack the `torch2.10` suffix. The affected packages are:

    `apex`, `block_sparse_attn`, `torchaudio`, `torchcodec`, `torchvision`, `triton`

    For example, `apex==0.1+mars3.8.2.2` is wrong. The correct version is `0.1+mars3.8.2.2torch2.10`. Uninstall and reinstall each affected package that has no `torch2.10` suffix:

    ```bash
    pip uninstall apex
    pip install apex==0.1+mars3.8.2.2torch2.10 \
        -i https://repos.mars-tech.com/r/hpcc-pypi/simple \
        --extra-index-url https://pypi.org/simple \
        --trusted-host repos.mars-tech.com
    ```

### Check the environment

Verify the installation:

```bash
python -c 'import vllm_mars; print(vllm_mars.__file__)'
python -c 'import torch; print(torch.cuda.is_available())'
```

Then start a model to test the installation — see [Start the inference service](../deployment/en.md#4-start-the-inference-service) in the Deployment guide.
