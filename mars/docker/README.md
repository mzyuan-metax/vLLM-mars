# vllm-mars 0.36 Docker 镜像（mars/docker/）

vLLM 0.36 Mars HTHPCC 移植栈的离线 Docker 镜像构建定义。本目录随版本分支
`v0.36.0-dev` 维护：Dockerfile 与构建脚本和源码同仓同分支，构建在 air-gapped
Mars GPU 真机上执行。

## 1. 镜像内容

自底向上（全离线构建）：

| 层 | 内容 |
|----|------|
| 基础 | ubuntu:22.04（离线包） |
| 系统工具 | 离线 deb（curl/vim/wget + 运行库） |
| Python | conda py3.12（HPCC 官方发行） |
| GPU 驱动 | Mars 驱动用户态（`-m umd`；内核驱动由宿主机提供） |
| SDK | HPCC SDK（HTHPCC SDK ≥ 3.10，`/opt/hpcc` + ldconfig） |
| 深度学习底座 | pytorch-mars 2.13.0 + triton-mars 3.6.0 + pyhtsml |
| 框架栈 | vllm 0.36.0（host，empty 构建）+ vllm_mars 0.36.0 + hcoplib 0.4.18 + mars eco 内核 + 运行闭包（`requirements-image-0.36.txt` 精确 pin） |
| 工具链 | gcc/g++/make（triton-mars 运行时 JIT 必需）+ 媒体库 |

组件版本与 tag 声明一致；镜像内默认 `WORKDIR /workspace`，离线 serving 环境变量
（`HF_HUB_OFFLINE=1`、`USE_PRECOMPILED_KERNEL=1`、`HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3` 等）已固化。

## 2. 构建（构建机）

系统 deb 工具包（`debs/`、`debs-toolchain/`、`xcb-libs/`）复用共享的
mars-hpcc-docker 检出（构建机 `~/mars-hpcc-docker/vllm-mars`，`DOCKER_KIT`
环境变量可覆盖）；大物料（conda/驱动/SDK/wheels）由 `build.sh` 从规范物料
目录 rsync 暂存进构建上下文（见 mars-hpcc-docker 根 AGENTS.md §2 物料清单）。

```bash
# 同步本目录到构建机后：
cd ~/vllm-mars-docker-036
bash build.sh          # 产出 registry.cn-shanghai.aliyuncs.com/insi-tech/vllm-mars:<tag>
```

tag 规则：`[框架版本(含SDK)]-torch2.13-py312-ubuntu22.04-amd64-RC日时分`
（`RC` = 非官方镜像标识，北京时间日时分；tag 禁 `+` 号）。`FW_TAG=` /
`RC_TAG=` 可覆盖复建。

## 3. 验证门禁

GPU 直通不用 `--gpus`（构建机 docker 无 GPU runtime），用显式设备节点：

```bash
# ① GPU 冒烟 + 导入探针（带卡）
docker run --rm --device /dev/htcd --device /dev/dri/renderD128 \
  --device /dev/dri/renderD129 --shm-size=16g <镜像> python -c "
import torch; assert torch.cuda.is_available()
x = torch.randn(256,256,device='cuda'); print('GPU matmul ok:', float((x@x).sum()))"

# ② 生成 e2e（gen_e2e.py，环境变量注入模型/TP/MTP）
docker run --rm --device /dev/htcd --device /dev/dri/renderD128 \
  --device /dev/dri/renderD129 --shm-size=16g \
  -v /path/to/models:/path/to/models \
  -e E2E_MODEL=/path/to/models/<model> -e E2E_TP=1 -e E2E_MTP=1 \
  <镜像> python /workspace/mars/docker/gen_e2e.py   # 期望 GEN_E2E_OK
```

性能对比门禁：容器内以与 `mars/benchmarks/results_036` 基线相同的 serve/bench
配置运行 `vllm bench serve`（text 通道），输出吞吐/TTFT/TPOT 与基线 JSON 对比，
偏差小方为通过。详见 `AGENTS.md`。

## 4. 运行示例

```bash
docker run --device /dev/htcd --device /dev/dri/renderD128 \
  --device /dev/dri/renderD129 --shm-size=16g \
  -v /path/to/model:/models/m -p 8000:8000 <镜像> \
  vllm serve /models/m --served-model-name m --tensor-parallel-size 2 \
    --trust-remote-code --max-model-len 8192 --gpu-memory-utilization 0.90
```

## 5. 免责声明

本镜像为实验性移植产物，按 "AS IS" 提供，不作任何明示或暗示的担保。使用问题
请联系仓库维护者。