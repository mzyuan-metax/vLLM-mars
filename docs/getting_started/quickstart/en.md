# Quickstart

[中文](/getting_started/quickstart/zh.md){ .md-button }

Currently the recommended way to start ***vLLM-mars*** is via *docker*.

- If you want to use docker, follow the [Deployment guide](../deployment/README.md) for the full steps.
- If you want to build the latest vllm-mars from source, refer to [Build from source](../installation/en.md#build-from-source).
- If you want to install a released vllm-mars wheel, refer to [Install the Release Wheel](../installation/en.md#install-the-release-wheel).

!!! note
    After v0.11.2, vllm-mars moved its `_C` and `_moe_C` kernels into a separate package named `hcoplib`.

    **hcoplib** is open-sourced at [mars-hcoplib](https://github.com/mars-HPCC/hcoplib) and would maintain its own release cycle. Please always install the corresponding version of hcoplib when using vLLM-mars.

    Though the *csrc* folder is still kept in this repo for development convenience, and there is no guarantee that the code is always in sync with hcoplib. Not only the performance but also the correctness may differ from hcoplib. 

    ***Please always use hcoplib for production usage.***

## Releases

*Below is version mapping to released plugin and hcoplib with hpcc*:

| plugin version | hpcc version | hcoplib version | docker image url |
| :---: | :---: | :---: | :---: |
| v0.29.0 | hpcc3.9.0.x | 0.4.14 | [vllm-mars:0.29.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.29.0-torch2.10) |
| v0.28.0 | hpcc3.8.2.x | 0.4.13 | [vllm-mars:0.28.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.28.0-torch2.10) |
| v0.27.0 | hpcc3.8.2.x | 0.4.12 | [vllm-mars:0.27.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.27.0-torch2.10) |
| v0.26.0 | hpcc3.8.2.x | 0.4.11 | [vllm-mars:0.26.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.26.0-torch2.10) |
| v0.25.0 | hpcc3.8.2.x | 0.4.10 | [vllm-mars:0.25.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.25.0-torch2.10) |
| v0.24.0 | hpcc3.8.2.x | 0.4.9 | [vllm-mars:0.24.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.24.0-torch2.10) |
| v0.23.0 | hpcc3.8.0.x | 0.4.8 | [vllm-mars:0.23.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.23.0-torch2.10) |
| v0.22.0 | hpcc3.8.0.x | 0.4.7 | [vllm-mars:0.22.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.22.0-torch2.10) |
| v0.21.0 | hpcc3.7.1.x | 0.4.6 | [vllm-mars:0.21.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.21.0-torch2.8) |
| v0.20.0 | hpcc3.7.0.x | 0.4.5 | [vllm-mars:0.20.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.20.0-torch2.8) |
| v0.19.0 | hpcc3.5.3.x | 0.4.4 | [vllm-mars:0.19.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.19.0-torch2.8) |
| v0.18.0 | hpcc3.5.3.x | 0.4.3 | [vllm-mars:0.18.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.18.0-torch2.8) |
| v0.17.0 | hpcc3.5.3.x | 0.4.2 | [vllm-mars:0.17.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.17.0-torch2.8) |
| v0.16.0 | N/A | N/A | Skipped |
| v0.15.0 | hpcc3.5.3.x | 0.4.1 | [vllm-mars:0.15.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.15.0-torch2.8) |
| v0.14.0 | hpcc3.5.3.x | 0.4.0 | [vllm-mars:0.14.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.14.0-torch2.8) |
| v0.13.0 | hpcc3.3.0.x | 0.3.1 | [vllm-mars:0.13.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.13.0-torch2.8) |
| v0.12.0 | hpcc3.3.0.x | 0.3.0 | [vllm-mars:0.12.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.12.0-torch2.8) |
| v0.11.2 | hpcc3.3.0.x | 0.2.0 | [vllm-mars:0.11.2](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.11.2-torch2.8) |
| v0.11.0 | hpcc3.3.0.x | 0.1.1 | [vllm-mars:0.11.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.11.0-torch2.6) |
| v0.10.2 | hpcc3.2.1.7 | N/A | [vllm-mars:0.10.2](https://developer.mars-tech.com/softnova/docker?package_name=vllm:hpcc.ai3.1.0.7-torch2.6-py310-ubuntu22.04-amd64) |
| v0.9.1 | hpcc3.0.0.5 | N/A | [vllm:0.9.1](https://developer.mars-tech.com/softnova/docker?package_name=vllm:hpcc.ai3.0.0.5-torch2.6-py310-ubuntu22.04-amd64) |
| v0.8.5 | hpcc2.33.1.13 | N/A | [vllm:0.8.5](https://developer.mars-tech.com/softnova/docker?package_name=vllm:hpcc.ai2.33.0.13-torch2.6-py310-ubuntu22.04-amd64) |

!!! warning "Usage Warning"
    **vLLM-mars is out of box via docker images provided above.**

    All the vllm tests are based on the related hpcc version. Using incorresponding version of hpcc for vllm may cause unexpected bugs or errors. This is not guaranteed.
