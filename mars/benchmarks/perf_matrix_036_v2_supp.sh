#!/bin/bash
# =============================================================================
# perf_matrix_036_v2.sh — vllm_mars 0.36 performance matrix (v2, fast method)
#
# v2 changes over perf_matrix_036.sh (per maintainer directive 2026-12-26):
#   - num_prompts = concurrency (reference test-non.py method) instead of
#     min(max(4*c, 32), 256): much faster at low concurrency, same metrics.
#   - One model (model x TP) runs straight through: serve once, sweep all
#     cells, stop. Blocks ordered so missing/failed blocks run first.
#   - VLM models get BOTH passes: "text" (LLM set, /v1/completions) and
#     "mm224" (VLM set, /v1/chat/completions + random-mm 224x224 bucket).
#   - GPU hygiene: pre-serve idle check with queue-wait; serve launched in its
#     own process group (setsid + pidfile); stop = kill process group by PID;
#     post-stop verification that no GPU process remains. No pkill -f.
#   - Qwen3.8-27B tp=1: --max-num-seqs 24 (single-card Mamba cache block
#     budget caps decode seqs at ~30; default 256 fails CUDA graph capture).
#   - Resumable: an existing result JSON skips the cell; a fully-done block
#     skips serving entirely.
#
# Metrics: `vllm bench serve --save-result` JSON per cell (raw metrics kept),
# aggregated later by aggr_perf.py into CSV + Markdown.
# =============================================================================
set -u
set +m  # no job control: background jobs stay in our process group so that
        # `setsid cmd &` execs in place and $! is the real serve PID/PGID.

VENV="${VENV:-$HOME/omni035-venv}"
RESULTS="${RESULTS:-$HOME/vllm-build/perf_results_036_v2}"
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
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-}"
# Air-gapped: never reach for huggingface.co (bench/serve resolve tokenizer +
# config locally from the model path).
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

IO_PAIRS=("3072 1024" "1024 1024" "256 256")
CONCURRENCY=(1 2 3 4 8 16 32 40 64 128)
MAX_MODEL_LEN=8192
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
MTP_NUM_SPEC=2

# model|path|modality(text/vlm)|mtp(0/1)
MODELS=(
  "Qwen3-32B|/mnt/data1/models/Qwen3-32B|text|0"
  "Qwen3-32B.w8a8|/mnt/data1/models/Qwen3-32B.w8a8|text|0"
  "Qwen3.5-4B|/mnt/data1/models/Qwen3.5-4B|vlm|1"
  "Qwen3.8-27B|/mnt/data1/models/Qwen3.8-27B|vlm|1"
  "Qwen4-35B-A3B|/mnt/data1/models/Qwen4-35B-A3B|vlm|1"
)

# Block order: gap/failed blocks first (w8a8 last-cell gap, Qwen3.5-4B tp2,
# Qwen3.8-27B tp1, Qwen4-35B-A3B tp2), then consistency re-runs of blocks
# already measured under the v1 method (num_prompts=4c, completions endpoint)
# so the final report is one coherent methodology.
# BLOCKS overridable via env: BLOCKS="Qwen4-35B-A3B|2" bash perf_matrix_036_v2_supp.sh
if [ -n "${BLOCKS:-}" ]; then
  IFS=' ' read -r -a BLOCKS <<< "$BLOCKS"
else
  BLOCKS=(
    "Qwen3.5-4B|2"
  )
fi

BUCKET_224='{(224, 224, 1): 1.0}'

log() { echo "[$(date +%m-%d\ %H:%M:%S)] $*"; }

gpu_busy() {
  # Returns 0 when ht-smi lists any GPU process (external load or leftover).
  ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -qE '^\| *[01] +[0-9]+'
}

wait_gpu_idle() { # timeout_s
  local waited=0
  while gpu_busy; do
    if [ "$waited" -ge "$1" ]; then return 1; fi
    log "GPU busy, waiting 60s ($waited/$1 s)"
    sleep 60; waited=$((waited + 60))
  done
  return 0
}

verify_gpu_released() { # timeout_s
  local waited=0
  while gpu_busy; do
    if [ "$waited" -ge "$1" ]; then
      log "WARN: GPU still busy after stop ($1 s); listing processes:"
      ht-smi 2>/dev/null | sed -n '/Process:/,$p' | head -8
      return 1
    fi
    sleep 10; waited=$((waited + 10))
  done
  return 0
}

wait_ready() { # port timeout_s pid
  local port=$1 timeout=$2 pidfile=$3 waited=0
  while [ "$waited" -lt "$timeout" ]; do
    if curl -s "http://127.0.0.1:${port}/health" -o /dev/null 2>/dev/null; then
      return 0
    fi
    if ! kill -0 "$pidfile" 2>/dev/null; then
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

for block in "${BLOCKS[@]}"; do
  IFS='|' read -r mname tp <<< "$block"
  # Resolve the model entry.
  mpath=""; mmodality=""; mmtp="0"
  for mentry in "${MODELS[@]}"; do
    IFS='|' read -r n p mod mt <<< "$mentry"
    if [ "$n" = "$mname" ]; then mpath=$p; mmodality=$mod; mmtp=$mt; break; fi
  done
  if [ -z "$mpath" ]; then log "SKIP unknown block $block"; continue; fi

  PORT=$(( 8100 + tp ))
  if [ "$tp" -eq 1 ]; then export CUDA_VISIBLE_DEVICES=1; else export CUDA_VISIBLE_DEVICES=0,1; fi
  MDIR="$RESULTS/${mname}_tp${tp}"
  mkdir -p "$MDIR"
  SLOG="$LOGDIR/serve_${mname}_tp${tp}.log"

  # Cell plan for this block.
  declare -a CELLS=()
  for iopair in "${IO_PAIRS[@]}"; do
    read -r in_len out_len <<< "$iopair"
    for c in "${CONCURRENCY[@]}"; do
      CELLS+=("${mname}_tp${tp}_io${in_len}x${out_len}_c${c}_text")
      if [ "$mmodality" = "vlm" ]; then
        CELLS+=("${mname}_tp${tp}_io${in_len}x${out_len}_c${c}_mm224")
      fi
    done
  done
  pending=0
  for cell in "${CELLS[@]}"; do [ -f "$MDIR/${cell}.done" ] || pending=$((pending + 1)); done
  if [ "$pending" -eq 0 ]; then
    log "BLOCK_DONE (all ${#CELLS[@]} cells) $mname tp=$tp — skip serving"
    continue
  fi
  log "BLOCK $mname tp=$tp pending=$pending/${#CELLS[@]}"

  # GPU hygiene: only serve when the cards are idle (queue, never grab).
  if ! wait_gpu_idle 1800; then
    log "SKIP_BLOCK $mname tp=$tp (GPU not idle after 1800s)"
    continue
  fi

  SPEC_ARGS=()
  if [ "$mmtp" = "1" ]; then
    SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_NUM_SPEC}}")
  fi
  EXTRA_ARGS=()
  if [ "$mname" = "Qwen3.8-27B" ] && [ "$tp" -eq 1 ]; then
    # Single-card Mamba cache budget: ~30 blocks; default max_num_seqs=256
    # fails CUDA graph capture. Cap below the budget.
    EXTRA_ARGS=(--max-num-seqs 24)
  fi

  log "SERVE $mname tp=$tp port=$PORT mtp=$mmtp extra=${EXTRA_ARGS[*]:-none}"
  # Launch under setsid so serve + EngineCore + workers form one process group
  # that we can tear down wholesale (plain kill of the frontend orphans the
  # workers, which then hold GPU memory — observed 2026-12-26). With `set +m`,
  # setsid execs in place (no fork): $! is the session leader = PGID.
  EAGER_ARGS=()
  if [ "${ENFORCE_EAGER:-0}" = "1" ]; then
    EAGER_ARGS=(--enforce-eager)
  fi
  setsid $VENV/bin/vllm serve "$mpath" \
    --tensor-parallel-size "$tp" \
    --port "$PORT" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --trust-remote-code \
    ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    ${EAGER_ARGS[@]+"${EAGER_ARGS[@]}"} >>"$SLOG" 2>&1 < /dev/null &
  SRV_PGID=$!
  sleep 2
  if ! kill -0 "$SRV_PGID" 2>/dev/null; then
    log "SERVE_FAIL $mname tp=$tp (process died at launch; see $SLOG)"
    continue
  fi

  if ! wait_ready "$PORT" 900 "$SRV_PGID"; then
    log "SERVER_FAILED $mname tp=$tp (see $SLOG)"
    kill -- -"$SRV_PGID" 2>/dev/null
    verify_gpu_released 180 || true
    continue
  fi
  log "SERVER_READY $mname tp=$tp (pgid=$SRV_PGID)"

  for iopair in "${IO_PAIRS[@]}"; do
    read -r in_len out_len <<< "$iopair"
    for c in "${CONCURRENCY[@]}"; do
      tl="${mname}_tp${tp}_io${in_len}x${out_len}_c${c}_text"
      run_bench "$MDIR/${tl}.done" "/v1/completions" "random" "$mpath" "$MDIR/${tl}.json" \
        --random-input-len "$in_len" --random-output-len "$out_len" \
        --max-concurrency "$c" --num-prompts "$c" --ignore-eos
      if [ "$mmodality" = "vlm" ]; then
        ml="${mname}_tp${tp}_io${in_len}x${out_len}_c${c}_mm224"
        run_bench "$MDIR/${ml}.done" "/v1/chat/completions" "random-mm" "$mpath" "$MDIR/${ml}.json" \
          --backend openai-chat \
          --random-input-len "$in_len" --random-output-len "$out_len" \
          --random-mm-bucket-config "$BUCKET_224" \
          --max-concurrency "$c" --num-prompts "$c" --ignore-eos
      fi
    done
  done

  log "STOP_SERVE $mname tp=$tp (pgid=$SRV_PGID)"
  kill -- -"$SRV_PGID" 2>/dev/null
  for _i in $(seq 1 12); do kill -0 "$SRV_PGID" 2>/dev/null || break; sleep 5; done
  kill -9 -- -"$SRV_PGID" 2>/dev/null
  if ! verify_gpu_released 300; then
    log "WARN $mname tp=$tp: GPU processes linger after stop — manual check needed"
  fi
  sleep 10
done

log "ALL_DONE"
echo "ALLDONE"
