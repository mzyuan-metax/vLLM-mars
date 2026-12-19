# vLLM-mars

## 概述

vLLM（高吞吐 LLM 推理与服务引擎）的 **Mars HTHPCC（hpcc）移植版**（本版本线）：以硬件插件
形态（`vllm_mars` 插件包）为 vLLM 提供 HPCC 后端，使 vLLM 运行于 Mars GPU。HPCC 提供
CUDA-like 后端，在 Mars 硬件上给出接近原生的 CUDA 体验。

> 上游源：[vllm-project/vLLM](https://github.com/vllm-project/vLLM)（Apache-2.0）。
> **Mars 版本**：`vllm0.10.2-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- vLLM 以硬件插件形态运行于 Mars GPU（HPCC 后端）；
- 两种安装方式：源码构建二进制 wheel 安装，或 `pip` 源码直装；
- 安装时插件将编译产物 `.so` 拷贝至 vllm 安装目录；vllm 重装后以 `vllm_mars_init` 初始化。

**不支持 / 已知限制**：
- 本版本线仅支持源码构建安装；
- 本分支未记录构建环境细节与验证数据，完整指引见主分支 [AGENTS.md](AGENTS.md)。

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | master | 当前版本线：跟踪最新上游适配，已完成真卡验证（见 AGENTS.md） |
| `0.10.2` | v0.10.2 | 早期 HPCC 后端插件形态；源码/wheel 双构建路径，`vllm_mars_init` 初始化 |

## 编译

前置条件：HPCC SDK 工具链（cu-bridge 编译链）与对应构建依赖；完整环境与包装目录见
[AGENTS.md](AGENTS.md)。

```bash
# 安装与本分支对应的 vllm host（版本号见概述发布标识；不引入多余依赖）
pip install vllm --no-deps
# 插件构建并安装，二选一：
pip install -r requirements/build.txt
python setup.py bdist_wheel && pip install dist/*.whl
# 或
pip install . -v --no-build-isolation
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

本版本线未记录验证数据；验证命令与真卡测试条件见主分支 [AGENTS.md](AGENTS.md)。

## 运行

```bash
# 若重装过 vllm，先初始化插件
vllm_mars_init
# 启动 OpenAI 兼容 API 服务
vllm serve <model>
```

- 模型：以对应 vLLM 版本的模型支持范围为准。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0）；若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.