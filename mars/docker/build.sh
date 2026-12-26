#!/usr/bin/env bash
# =============================================================================
# vllm-mars 0.36 镜像构建脚本（在离线构建机上执行）
#
# 本目录（版本分支 mars/docker/）只携带构建定义（Dockerfile + requirements +
# 验证脚本）；系统 deb 工具包（debs/ debs-toolchain/ xcb-libs/）复用共享的
# mars-hpcc-docker 检出（构建机 ~/mars-hpcc-docker/vllm-mars，DOCKER_KIT 可覆盖）。
#
# 用法:
#   bash build.sh                     # 默认 0.36 线 + ubuntu22.04/amd64
#   RC_TAG=RC270100 bash build.sh     # 指定 RC tag（复建同 tag）
#   FW_TAG=0.36.<sha>.hpcc3.10.2.6 bash build.sh   # 覆盖框架版本字段
#
# 物料位置/版本均可用环境变量覆盖（见下）。构建前逐项校验物料存在性。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

# ----------------------------- 命名 -----------------------------------------
REGISTRY="${REGISTRY:-registry.cn-shanghai.aliyuncs.com}"
NAMESPACE="${NAMESPACE:-insi-tech}"
FRAMEWORK="${FRAMEWORK:-vllm-mars}"

# ----------------------- 组件版本（当前发布线：0.36） ------------------------
HPCC_SDK_VERSION="${HPCC_SDK_VERSION:-3.10.2.6}"
MARS_DRIVER_VERSION="${MARS_DRIVER_VERSION:-3.100.2}"
TORCH_VERSION="${TORCH_VERSION:-2.13.0+mars3.10.2.6}"
TRITON_VERSION="${TRITON_VERSION:-3.6.0+mars3.10.2.6torch2.13}"
VLLM_VERSION="${VLLM_VERSION:-0.36.0}"
VLLM_MARS_FULL="${VLLM_MARS_FULL:-0.36.0+hpcc3.10.2.6.torch2.13.0}"
HCOP_LIB_VERSION="${HCOP_LIB_VERSION:-0.4.18+ge95d202.hpcc3.10.2.6.torch2.13}"
PY_VERSION="${PY_VERSION:-py312}"
OS_TAG="${OS_TAG:-ubuntu22.04}"
ARCH_TAG="${ARCH_TAG:-amd64}"
BASE_IMAGE="${BASE_IMAGE:-ubuntu:22.04}"

# --------------------------- 物料路径（构建机） ------------------------------
MATERIALS_HOME="${MATERIALS_HOME:-$HOME/mars-hpcc-docker-materials}"
CONDA_TAR="${CONDA_TAR:-/mnt/data1/pkgs/${HPCC_SDK_VERSION}/.layerspec/conda-py312-x86_64.tar}"
DRIVER_RUN="${DRIVER_RUN:-/mnt/data1/pkgs/mars-driver-${MARS_DRIVER_VERSION}-deb-x86_64.run}"
SDK_DIR="${SDK_DIR:-/mnt/data1/pkgs/hpcc-sdk-${HPCC_SDK_VERSION}}"
WHEELS_DIR="${WHEELS_DIR:-${MATERIALS_HOME}/wheels}"
# 共享 deb 工具包（debs/ debs-toolchain/ xcb-libs/），来自 mars-hpcc-docker 检出
DOCKER_KIT="${DOCKER_KIT:-$HOME/mars-hpcc-docker/vllm-mars}"

# --------------------------- 镜像 tag 生成 -----------------------------------
# 规则: [框架版本(含SDK)]-torchX.Y-pyZZZ-OS-ARCH-RCDDHHMM
# 注意: docker/OCI tag 不允许 '+'，wheel 本地版本的 '+' 渲染为 '.'
#   0.36.0+hpcc3.10.2.6.torch2.13.0  ->  0.36.hpcc3.10.2.6（无 sha 后缀时）
#   带 sha 的线用 FW_TAG 显式覆盖，如 0.36.be83db9.hpcc3.10.2.6
FW_TAG="${FW_TAG:-}"
if [ -z "$FW_TAG" ]; then
    FW_TAG="${VLLM_MARS_FULL%%.torch*}"                 # 0.36.0+hpcc3.10.2.6
    FW_TAG="$(sed -E 's/^([0-9]+\.[0-9]+)\.0\+/\1+/' <<<"$FW_TAG" | tr '+' '.')"
fi
TORCH_TAG="torch$(cut -d. -f1,2 <<<"$TORCH_VERSION")"
# RC 日时分按北京时间（构建机可能为 UTC 时区，必须显式 TZ）
RC_TAG="${RC_TAG:-RC$(TZ=Asia/Shanghai date +%d%H%M)}"
TAG="${FW_TAG}-${TORCH_TAG}-${PY_VERSION}-${OS_TAG}-${ARCH_TAG}-${RC_TAG}"
IMAGE="${REGISTRY}/${NAMESPACE}/${FRAMEWORK}:${TAG}"

# --------------------------- 物料校验 ----------------------------------------
missing=0
for item in "$CONDA_TAR:conda-py312" "$DRIVER_RUN:mars-driver" "$SDK_DIR:hpcc-sdk" "$WHEELS_DIR:wheels" "$DOCKER_KIT/debs:debs" "$DOCKER_KIT/debs-toolchain:debs-toolchain" "$DOCKER_KIT/xcb-libs:xcb-libs"; do
    path="${item%%:*}"; name="${item##*:}"
    if [ ! -e "$path" ]; then
        echo "[material] MISSING ${name}: ${path}" >&2
        missing=1
    else
        echo "[material] ok ${name}: ${path}"
    fi
done
[ "$missing" -eq 0 ] || { echo "物料缺失，终止构建（见 mars-hpcc-docker 根 AGENTS.md §2 物料清单）" >&2; exit 1; }

# 关键 wheel 存在性抽查
for pat in "torch-${TORCH_VERSION}-cp312" "triton-${TRITON_VERSION}-cp312" \
           "vllm-${VLLM_VERSION}-cp312" "vllm_mars-${VLLM_MARS_FULL}-cp312" \
           "hcoplib-${HCOP_LIB_VERSION}-cp312" "meteorjson-3.13.0" \
           "qwen_sparse_attn-" "mamba_ssm-" "xformers-"; do
    if ! ls "$WHEELS_DIR"/${pat}*.whl >/dev/null 2>&1; then
        echo "[material] MISSING wheel matching: ${pat}*.whl in ${WHEELS_DIR}" >&2
        missing=1
    fi
done
[ "$missing" -eq 0 ] || exit 1

# --------------------------- deb 工具包入目录 --------------------------------
# 本目录自带 Dockerfile/requirements；COPY 源（debs 等）从共享工具包同步进来
for d in debs debs-toolchain xcb-libs; do
    rsync -a --delete "$DOCKER_KIT/$d/" "$d/"
done

# --------------------------- 物料暂存进构建上下文 ----------------------------
# BuildKit bind-mount source 相对构建上下文解析，大物料先 rsync 进本目录
# （幂等；首次约 12GB，之后增量）。SKIP_STAGE=1 可跳过（已暂存时）。
if [ "${SKIP_STAGE:-0}" != "1" ]; then
    mkdir -p materials
    echo "[stage] conda  : $CONDA_TAR -> materials/conda-py312-x86_64.tar"
    rsync -aL "$CONDA_TAR" materials/conda-py312-x86_64.tar
    echo "[stage] driver : $DRIVER_RUN -> materials/mars-driver.run"
    # -L: dereference symlinks (model-free default paths may be symlinks on the build machine)
    rsync -aL "$DRIVER_RUN" materials/mars-driver.run
    echo "[stage] sdk    : $SDK_DIR -> materials/hpcc-sdk/  (首次约 6GB)"
    rsync -a "$SDK_DIR/" materials/hpcc-sdk/
    echo "[stage] wheels : $WHEELS_DIR -> wheels/  (首次约 6GB)"
    rsync -a "$WHEELS_DIR/" wheels/
fi

# --------------------------- 构建 --------------------------------------------
LOG="build-$(date +%Y%m%d-%H%M%S).log"
echo "[build] image  : ${IMAGE}"
echo "[build] base   : ${BASE_IMAGE}"
echo "[build] log    : ${LOG}"

docker build \
    --file Dockerfile \
    --progress=plain \
    --build-arg BASE_IMAGE="$BASE_IMAGE" \
    --build-arg HPCC_SDK_VERSION="$HPCC_SDK_VERSION" \
    --build-arg MARS_DRIVER_VERSION="$MARS_DRIVER_VERSION" \
    --build-arg TORCH_VERSION="$TORCH_VERSION" \
    --build-arg TRITON_VERSION="$TRITON_VERSION" \
    --build-arg VLLM_VERSION="$VLLM_VERSION" \
    --build-arg VLLM_MARS_VERSION="$VLLM_MARS_FULL" \
    --build-arg HCOP_LIB_VERSION="$HCOP_LIB_VERSION" \
    --tag "$IMAGE" \
    --tag "${FRAMEWORK}:0.36-dev-${OS_TAG}-${ARCH_TAG}" \
    . 2>&1 | tee "$LOG"

echo
echo "[build] DONE: ${IMAGE}"
echo "[build] 本地别名: ${FRAMEWORK}:0.36-dev-${OS_TAG}-${ARCH_TAG}"
echo "[next ] 验证门禁见 README.md（GPU 冒烟 + 导入探针 + 生成 e2e），通过后按规范推送"