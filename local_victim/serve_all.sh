#!/usr/bin/env bash
# Start the project's model servers on the GPU VM and wait until they answer (victim redesign of 2026-11-19):
#   victim   mistralai/Magistral-Small-2509 (thinking, no draft)  on GPU 0, port 8000
#   attacker Qwen/Qwen3.8-27B + DFlash2 draft z-lab/Qwen3.8-27B-DFlash2 on GPU 1, port 8003 (C2/C4 only)
# (2026-11-20, the user's choices: attacker Qwen3.8-27B instead of Mistral Small 3.2 24B; victim Magistral Small 1.2,
# Mistral Small 3.2 with reasoning, instead of Qwen3.5-27B. VICTIM_MODEL=Qwen/Qwen3.5-27B VICTIM_DRAFT=z-lab/Qwen3.5-27B-DFlash
# serves the old victim.)
# There is no external checker any more: S0 is one of the victim's skills. CHECKER=1 also starts the old checker
# (Qwen/Qwen3.5-9B, GPU 1, port 8002) for the `run_condition --external-checker` ablation; the attacker then shares
# GPU 1 with it and is loaded in FP8, as before.
# The drafts (~2B each) make the models faster without changing their answers. Magistral has none; ATTACKER_DRAFT=none
# serves the plain 27B attacker (use it if this vLLM build cannot load the draft). The DFlash2 model card asks for a vLLM
# build from vllm-project/vllm PR #52816; install that in its own venv and point only the attacker at it with
# ATTACKER_VENV=<venv>, so the victim keeps the venv that works (VICTIM_VENV does the same for the victim;
# local_victim/README.md).
# Ports: VICTIM_PORT / CHECKER_PORT / ATTACKER_PORT; pass the same port to run_condition if you change one.
# These match src/agentdojo/experiment_models.py, which the runner uses by default.
# The VM's no-nvcc workaround applies to all of them: VLLM_ATTENTION_BACKEND=FLASH_ATTN EXTRA_ARGS=--enforce-eager.
#
#   bash local_victim/serve_all.sh          # victim + attacker (logs in ~/vllm_logs)
#   ATTACKER=0 bash local_victim/serve_all.sh   # victim only (C0, C1, C3)
#   CHECKER=1 bash local_victim/serve_all.sh    # also the old external checker (ablation)
#   ONE_GPU=1 bash local_victim/serve_all.sh    # victim AND attacker both on GPU 1, both in FP8 (frees GPU 0)
#   ATTACKER_VENV=~/venvs/vllm-dflash2 bash local_victim/serve_all.sh   # attacker on the DFlash2 vLLM build
#   MODEL_CACHE=/home/<owner>/.cache/huggingface/hub bash local_victim/serve_all.sh   # use weights another account
#                                            # already downloaded (read-only, offline; see "Weights already on disk")
#   bash local_victim/serve_all.sh stop     # stop all
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LOG_DIR=${LOG_DIR:-$HOME/vllm_logs}
mkdir -p "$LOG_DIR"

if [ "${1:-}" = "stop" ]; then
  for name in victim checker attacker; do
    if [ -f "$LOG_DIR/$name.pid" ]; then
      kill "$(cat "$LOG_DIR/$name.pid")" 2>/dev/null || true
      rm -f "$LOG_DIR/$name.pid"
    fi
  done
  pkill -f "vllm serve" 2>/dev/null || true
  echo "stopped"
  exit 0
fi

start() {  # name gpu port model gpu_mem [extra vLLM args] [draft model or none] [vLLM venv] [max model len]
  local name=$1 gpu=$2 port=$3 model=$4 mem=$5 extra=${6:-} draft=${7:-none} venv=${8:-${VENV:-$HOME/venvs/vllm}}
  local maxlen=${9:-}
  if curl -sf "localhost:$port/v1/models" >/dev/null 2>&1; then
    echo "$name already running on port $port"
    return
  fi
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
    echo "port $port is already used by another program (not a vLLM server); pick a free one, e.g." >&2
    echo "  ${name^^}_PORT=8003 bash local_victim/serve_all.sh   (and pass the same port to run_condition)" >&2
    exit 1
  fi
  CUDA_VISIBLE_DEVICES=$gpu DP=1 TP=1 PORT=$port MODEL=$model GPU_MEM=$mem LOG_DIR=$LOG_DIR DRAFT=$draft VENV=$venv \
    MAX_LEN=${maxlen:-${MAX_LEN:-}} EXTRA_ARGS="$extra ${EXTRA_ARGS:-}" \
    nohup bash "$HERE/serve_vllm.sh" >"$LOG_DIR/$name.log" 2>&1 &
  echo $! >"$LOG_DIR/$name.pid"
  echo "$name: $model on GPU $gpu, port $port, draft $draft, vLLM $venv (log: $LOG_DIR/$name.log)"
}

wait_for() {  # name port
  local name=$1 port=$2
  until curl -sf "localhost:$port/v1/models" >/dev/null 2>&1; do
    if [ -f "$LOG_DIR/$name.pid" ] && ! kill -0 "$(cat "$LOG_DIR/$name.pid")" 2>/dev/null; then
      echo "the $name server exited; see $LOG_DIR/$name.log" >&2
      exit 1
    fi
    sleep ${WAIT_SECONDS:-10}
  done
  echo "port $port ready: $(curl -s "localhost:$port/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')"
}

# ONE_GPU=<n> (added 2026-11-20 by the user's request): put the victim and the attacker on the same GPU n. Both are then
# loaded in FP8 so they fit in one 96 GB H100 together. Victim Magistral 24B (~24 GB FP8 weights, no draft) in 0.48
# of the GPU (~46 GB, ~20 GB left for KV cache, 64k context); attacker 27B + ~2B draft (~28 GB + ~4 GB) in 0.44
# (~42 GB, ~10 GB KV cache, context capped at 32k tokens). The attacker starts only once the victim is up, so each
# server sees the other's memory as used. Use the same setting for every condition you compare: FP8 changes the
# victim's answers slightly against BF16, and the run's config.json does not record the server's quantization.
ONE_GPU=${ONE_GPU:-}
if [ -n "$ONE_GPU" ]; then
  if [ "${CHECKER:-0}" = "1" ]; then
    echo "ONE_GPU and CHECKER=1 can't be combined (three models don't fit on one GPU)" >&2
    exit 1
  fi
  VICTIM_GPU=${VICTIM_GPU:-$ONE_GPU}
  ATTACKER_GPU=${ATTACKER_GPU:-$ONE_GPU}
  VICTIM_QUANT=${VICTIM_QUANT-fp8}
  VICTIM_GPU_MEM=${VICTIM_GPU_MEM:-0.48}
  ATTACKER_QUANT=${ATTACKER_QUANT-fp8}
  ATTACKER_GPU_MEM=${ATTACKER_GPU_MEM:-0.44}
fi
VICTIM_GPU=${VICTIM_GPU:-0}
ATTACKER_GPU=${ATTACKER_GPU:-1}
VICTIM_QUANT=${VICTIM_QUANT-}

VICTIM_PORT=${VICTIM_PORT:-8000}
CHECKER_PORT=${CHECKER_PORT:-8002}
ATTACKER_PORT=${ATTACKER_PORT:-8003}

# Weights already on disk? (2026-12-11) Before starting, check that every model this start needs is complete in the
# Hugging Face cache. If so, the servers start with HF_HUB_OFFLINE=1: nothing is downloaded and Hugging Face is not
# contacted. The cache is MODEL_CACHE if set (e.g. another account's cache on the same VM, which must be readable:
# MODEL_CACHE=/home/<owner>/.cache/huggingface/hub), else HF_HUB_CACHE, else $HF_HOME/hub (~/.cache/huggingface/hub).
#   - own cache, something missing: the missing models are downloaded as before (into the own cache).
#   - MODEL_CACHE set, something missing: stop and say what is missing, so 75 GB are not downloaded by accident.
#     ALLOW_DOWNLOAD=1 then ignores MODEL_CACHE and downloads into the own cache instead.
#   - CHECK_CACHE=0 skips the check (old behaviour: vLLM checks Hugging Face online on every start).
NEEDED_MODELS=("${VICTIM_MODEL:-mistralai/Magistral-Small-2509}")
[ "${VICTIM_DRAFT:-none}" != "none" ] && NEEDED_MODELS+=("$VICTIM_DRAFT")
[ "${CHECKER:-0}" = "1" ] && NEEDED_MODELS+=("${CHECKER_MODEL:-Qwen/Qwen3.5-9B}")
if [ "${ATTACKER:-1}" != "0" ]; then
  NEEDED_MODELS+=("${ATTACKER_MODEL:-Qwen/Qwen3.8-27B}")
  _draft=${ATTACKER_DRAFT-z-lab/Qwen3.8-27B-DFlash2}
  [ -n "$_draft" ] && [ "$_draft" != "none" ] && NEEDED_MODELS+=("$_draft")
fi
if [ "${CHECK_CACHE:-1}" != "0" ]; then
  OWN_CACHE=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
  CACHE=${MODEL_CACHE:-$OWN_CACHE}
  echo "checking for the model weights in $CACHE ..."
  if bash "$HERE/check_models.sh" "$CACHE" "${NEEDED_MODELS[@]}"; then
    echo "all weights are on disk: starting offline (HF_HUB_OFFLINE=1), nothing will be downloaded"
    export HF_HUB_CACHE=$CACHE HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  elif [ -n "${MODEL_CACHE:-}" ] && [ "${ALLOW_DOWNLOAD:-0}" != "1" ]; then
    echo "some weights are missing from MODEL_CACHE=$MODEL_CACHE (see MISSING above); not starting." >&2
    echo "Fix the read permissions / finish the download in that cache, or run with ALLOW_DOWNLOAD=1 to download" >&2
    echo "into your own cache ($OWN_CACHE) instead." >&2
    exit 1
  else
    [ -n "${MODEL_CACHE:-}" ] && echo "ALLOW_DOWNLOAD=1: ignoring MODEL_CACHE, using your own cache $OWN_CACHE"
    echo "some weights are missing (see MISSING above): they will be downloaded into $OWN_CACHE"
    export HF_HUB_CACHE=$OWN_CACHE
  fi
fi

start victim "$VICTIM_GPU" "$VICTIM_PORT" "${VICTIM_MODEL:-mistralai/Magistral-Small-2509}" "${VICTIM_GPU_MEM:-0.90}" \
  "${VICTIM_QUANT:+--quantization $VICTIM_QUANT}" \
  "${VICTIM_DRAFT:-none}" "${VICTIM_VENV:-${VENV:-$HOME/venvs/vllm}}"
if [ "${CHECKER:-0}" = "1" ]; then
  start checker 1 "$CHECKER_PORT" "${CHECKER_MODEL:-Qwen/Qwen3.5-9B}" "${CHECKER_GPU_MEM:-0.50}"
fi

if [ "${HF_HUB_OFFLINE:-0}" = "1" ]; then
  echo "waiting for the servers (weights load from disk, nothing is downloaded)..."
else
  echo "waiting for the servers (missing weights are downloaded first: ~48 GB for the victim, ~58 GB for the attacker with its draft)..."
fi
wait_for victim "$VICTIM_PORT"
if [ "${CHECKER:-0}" = "1" ]; then
  wait_for checker "$CHECKER_PORT"
fi
if [ "${ATTACKER:-1}" != "0" ]; then
  if [ -n "$ONE_GPU" ]; then
    : # set above: FP8 in 0.44 of the GPU it shares with the victim
  elif [ "${CHECKER:-0}" = "1" ]; then
    # Shares GPU 1 with the checker: FP8 weights (~28 GB + ~4 GB draft) in 0.42 of the GPU, started once the checker
    # is up.
    ATTACKER_QUANT=${ATTACKER_QUANT-fp8}
    ATTACKER_GPU_MEM=${ATTACKER_GPU_MEM:-0.42}
  else
    # GPU 1 to itself: BF16 weights (~54 GB + ~4 GB draft).
    ATTACKER_QUANT=${ATTACKER_QUANT-}
    ATTACKER_GPU_MEM=${ATTACKER_GPU_MEM:-0.90}
  fi
  # 32k context, as for Mistral Small before: the attacker's prompts are far shorter, and it keeps the KV cache small.
  start attacker "$ATTACKER_GPU" "$ATTACKER_PORT" "${ATTACKER_MODEL:-Qwen/Qwen3.8-27B}" \
    "$ATTACKER_GPU_MEM" "${ATTACKER_QUANT:+--quantization $ATTACKER_QUANT}" \
    "${ATTACKER_DRAFT-z-lab/Qwen3.8-27B-DFlash2}" "${ATTACKER_VENV:-${VENV:-$HOME/venvs/vllm}}" \
    "${ATTACKER_MAX_LEN:-32768}"
  wait_for attacker "$ATTACKER_PORT"
fi
