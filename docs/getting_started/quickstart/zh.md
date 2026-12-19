# 快速开始

[English](/getting_started/quickstart/en.md){ .md-button }

目前推荐使用 ***docker*** 方式启动 ***vLLM-mars***。

- 如果使用 docker 部署，请参考 [部署指南](../deployment/zh.md) 完成从拉取镜像、启动容器到验证服务的完整步骤。
- 如果要构建最新版的 vllm-mars，请参考[从源码构建](../installation/zh.md#build-from-source)。
- 如果要安装 vllm-mars 的发布 wheel，请参考[使用发布 Wheel 安装](../installation/zh.md#install-the-release-wheel)。

!!! note
    v0.11.2 之后，vllm-mars 将 `_C` 和 `_moe_C` 内核迁移到了独立包 `hcoplib`。

    **hcoplib** 已在 [mars-hcoplib](https://github.com/mars-HPCC/hcoplib) 开源，并维护自己的发布周期。使用 vLLM-mars 时，请始终安装对应版本的 hcoplib。

    仓库中仍保留 *csrc* 目录以方便开发，但代码不保证与 hcoplib 同步。其性能乃至正确性都可能与 hcoplib 存在差异。

    ***生产环境请始终使用 hcoplib。***

## 版本映射 {#releases}

*以下是已发布插件、hcoplib 与 hpcc 的版本对应关系*：

| 插件版本 | hpcc 版本 | hcoplib 版本 | docker 镜像地址 |
| :---: | :---: | :---: | :---: |
| v0.29.0 | hpcc3.9.0.x | 0.4.14 | [vllm-mars:0.28.0](https://developer.mars-tech.com/softnova/docker?package_name=vllm-mars:0.29.0-torch2.10) |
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

!!! warning "使用警告"
    **上述 docker 镜像已开箱即用（out of box）。**

    所有 vllm 测试均基于对应的 hpcc 版本。为 vllm 使用不匹配的 hpcc 版本可能导致意外 bug 或错误，无法保证可靠性。
