# setup HPCC path
DEFAULT_DIR="/opt/hpcc"
export HPCC_PATH="/opt/hpcc"

# setup CUDA && cu-bridge
export CUDA_PATH=/usr/local/cuda
export CUCC_PATH=${HPCC_PATH}/tools/cu-bridge

# update PATH
export PATH=${CUDA_PATH}/bin:${HPCC_PATH}/htgpu_llvm/bin:${HPCC_PATH}/bin:${CUCC_PATH}/tools:${CUCC_PATH}/bin:${PATH}
export LD_LIBRARY_PATH=${HPCC_PATH}/lib:${HPCC_PATH}/ompi/lib:${HPCC_PATH}/htgpu_llvm/lib:${LD_LIBRARY_PATH}

export VLLM_INSTALL_PUNICA_KERNELS=1