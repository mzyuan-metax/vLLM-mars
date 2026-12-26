#!/bin/bash
# =============================================================================
# perf_matrix_036.sh — vllm_mars 0.36 performance matrix
#
# For each (model, tensor-parallel): start `vllm serve`, sweep
# (input/output length × concurrency), save one JSON per run via
# `vllm bench serve --save-result`. Resumable (marker files skip completed).
#
# Models / modalities / feasible TP (64GB Mars GPU x2):
#   Qwen3-32B      text  TP=2   (62GB weights; 1 GPU OOM)
#   Qwen3.5-4B     vlm   TP=1,2
#   Qwen3.8-27B    vlm   TP=1,2
#   Qwen4-35B-A3B  vlm   TP=2   (106GB MoE)
# VLM models run BOTH text and multimodal (224x224 image) modes.
# =============================================================================
set -u

VENV="${VENV:-$HOME/omni035-venv}"
RESULTS="${RESULTS:-$HOME/vllm-build/perf_results_036}"
LOGDIR="$RESULTS/logs"
mkdir -p "$RESULTS" "$LOGDIR"

export HPCC_PATH=/opt/hpcc
export CUCC_PATH=$HPCC_PATH/tools/cu-bridge
export CUDA_PATH=$HPCC_PATH/tools/cu-bridge
export PATH=$CUDA_PATH/bin:$VENV/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$CUCC_PATH/tools:$CUCC_PATH/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/ompi/lib:$HPCC_PATH/htgpu_llvm/lib:$VENV/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export USE_PRECOMPILED_KERNEL=1
# Air-gapped: never reach for huggingface.co (bench/serve resolve tokenizer +
# config locally from the model path).
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

IO_PAIRS=("3072 1024" "1024 1024" "256 256")
CONCURRENCY=(1 2 3 4 8 16 32 40 64 128)
MAX_MODEL_LEN=8192
GPU_MEM_UTIL=0.90

# model|path|modality(text/vlm)|tp list|mtp(0/1)
# High-perf config: torch.compile + cudagraph (no enforce_eager); MTP
# speculative decoding for models with a built-in MTP head. fp8 quantization
# is unsupported on this platform, so only the W8A8 Qwen3-32B variant is added.
MODELS=(
  "Qwen3-32B|/mnt/data1/models/Qwen3-32B|text|2|0"
  "Qwen3-32B.w8a8|/mnt/data1/models/Qwen3-32B.w8a8|text|2|0"
  "Qwen3.5-4B|/mnt/data1/models/Qwen3.5-4B|vlm|1 2|1"
  "Qwen3.8-27B|/mnt/data1/models/Qwen3.8-27B|vlm|1 2|1"
  "Qwen4-35B-A3B|/mnt/data1/models/Qwen4-35B-A3B|vlm|2|1"
)
MTP_NUM_SPEC=2

BUCKET_224='{(224, 224, 1): 1.0}'

log() { echo "[$(date +%H:%M:%S)] $*"; }

num_prompts_for() {
  local c=$1 np=$(( c * 4 ))
  [ "$np" -lt 32 ] && np=32
  [ "$np" -gt 256 ] && np=256
  echo "$np"
}

wait_ready() { # port timeout_s srv_pid
  local port=$1 timeout=$2 pid=$3 waited=0
  while [ "$waited" -lt "$timeout" ]; do
    if curl -s "http://127.0.0.1:${port}/health" -o /dev/null 2>/dev/null; then
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      return 1  # server process died
    fi
    sleep 5; waited=$((waited + 5))
  done
  return 1
}

# run_bench marker endpoint dataset model jsonpath -- [bench args...]
# Runs the bench in the background and treats the result JSON's appearance as
# the completion signal. `vllm bench serve` can linger after writing its result
# on HPCC (GPU queue teardown may hang in the driver), so once the JSON exists
# we allow a short grace period for a natural exit and then kill the leftover
# process. This keeps the matrix advancing instead of stalling on a bench that
# finished its work but will not exit.
run_bench() {
  local marker=$1 endpoint=$2 dataset=$3 model=$4 jsonpath=$5; shift 5
  if [ -f "$marker" ]; then log "SKIP (done) $(basename "$marker")"; return 0; fi
  log "RUN $(basename "$marker")"
  local benchlog="$LOGDIR/bench_$(basename "$marker").log"
  rm -f "$jsonpath"
  $VENV/bin/vllm bench serve \
      --host 127.0.0.1 --port "$PORT" --endpoint "$endpoint" \
      --model "$model" --dataset-name "$dataset" "$@" \
      --save-result --result-dir "$RESULTS" --result-filename "$jsonpath" \
      >>"$benchlog" 2>&1 &
  local bp=$!
  local waited=0 MAXWAIT=5400
  while kill -0 "$bp" 2>/dev/null; do
    if [ -f "$jsonpath" ]; then sleep 8; break; fi
    if [ "$waited" -ge "$MAXWAIT" ]; then break; fi
    sleep 5; waited=$((waited + 5))
  done
  if [ -f "$jsonpath" ]; then
    kill "$bp" 2>/dev/null
    for _i in 1 2 3; do kill -0 "$bp" 2>/dev/null || break; sleep 1; done
    kill -9 "$bp" 2>/dev/null; wait "$bp" 2>/dev/null
    touch "$marker"
    log "DONE $(basename "$marker")"
  else
    kill "$bp" 2>/dev/null
    for _i in 1 2 3; do kill -0 "$bp" 2>/dev/null || break; sleep 1; done
    kill -9 "$bp" 2>/dev/null; wait "$bp" 2>/dev/null
    log "FAIL $(basename "$marker") (no json; see $benchlog)"
  fi
}

for mentry in "${MODELS[@]}"; do
  IFS='|' read -r mname mpath mmodality mtps mmtp <<< "$mentry"
  for tp in $mtps; do
    PORT=$(( 8100 + tp ))
    if [ "$tp" -eq 1 ]; then export CUDA_VISIBLE_DEVICES=1; else export CUDA_VISIBLE_DEVICES=0,1; fi
    MDIR="$RESULTS/${mname}_tp${tp}"
    mkdir -p "$MDIR"
    SLOG="$LOGDIR/serve_${mname}_tp${tp}.log"

    log "SERVE $mname tp=$tp port=$PORT mtp=$mmtp"
    SPEC_ARGS=()
    if [ "$mmtp" = "1" ]; then
      SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_NUM_SPEC}}")
    fi
    $VENV/bin/vllm serve "$mpath" \
      --tensor-parallel-size "$tp" \
      --port "$PORT" \
      --max-model-len "$MAX_MODEL_LEN" \
      --gpu-memory-utilization "$GPU_MEM_UTIL" \
      ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
      >>"$SLOG" 2>&1 &
    SRV_PID=$!
    if ! wait_ready "$PORT" 900 "$SRV_PID"; then
      log "SERVER_FAILED $mname tp=$tp (see $SLOG)"
      kill "$SRV_PID" 2>/dev/null; wait "$SRV_PID" 2>/dev/null
      continue
    fi
    log "SERVER_READY $mname tp=$tp"

    for iopair in "${IO_PAIRS[@]}"; do
      read -r in_len out_len <<< "$iopair"
      for c in "${CONCURRENCY[@]}"; do
        np=$(num_prompts_for "$c")
        tl="${mname}_tp${tp}_io${in_len}x${out_len}_c${c}_text"
        run_bench "$MDIR/${tl}.done" "/v1/completions" "random" "$mpath" "$MDIR/${tl}.json" \
          --random-input-len "$in_len" --random-output-len "$out_len" \
          --max-concurrency "$c" --num-prompts "$np" --extra-body '{"ignore_eos": true}'
        if [ "$mmodality" = "vlm" ]; then
          ml="${mname}_tp${tp}_io${in_len}x${out_len}_c${c}_mm224"
          run_bench "$MDIR/${ml}.done" "/v1/chat/completions" "random-mm" "$mpath" "$MDIR/${ml}.json" \
            --backend openai-chat \
            --random-input-len "$in_len" --random-output-len "$out_len" \
            --random-mm-bucket-config "$BUCKET_224" \
            --max-concurrency "$c" --num-prompts "$np" --extra-body '{"ignore_eos": true}'
        fi
      done
    done

    log "STOP_SERVE $mname tp=$tp"
    kill "$SRV_PID" 2>/dev/null
    wait "$SRV_PID" 2>/dev/null
    sleep 10
  done
done

log "ALL_DONE"
echo "ALLDONE"
