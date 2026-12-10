#!/usr/bin/env bash
# One 4-hour Slurm job of a run_condition run (VM on Slurm since 2026-12-10: 1 GPU per user, 4 h per job).
#
# Each job starts the model servers on its own GPU, runs `run_condition` with the arguments you give, and stops the
# servers. When the 4 hours run out, Slurm kills the job; the runner saves a checkpoint after every trial, so the next
# job with the same arguments resumes where this one stopped. Submit several jobs with the same --job-name and
# --dependency=singleton: Slurm then runs them one after another. When the run finishes, the job cancels the rest.
#
#   for i in $(seq 9); do
#     sbatch --job-name=c1-final --dependency=singleton slurm/run_condition.sbatch --condition C1 ...
#   done
#
# Victim only for C0, C1 and C3; victim and attacker for C2, C4 and C0E. Both are served on the one GPU in FP8
# (ONE_GPU, the same setup as the earlier runs), and the attacker without its draft model (ATTACKER_DRAFT=none).
# Ports come from the job id, so two jobs on the same node (yours and your partner's) never share a server.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

GPU=${CUDA_VISIBLE_DEVICES:-0}
GPU=${GPU%%,*}
export LOG_DIR="$HOME/vllm_logs/job-${SLURM_JOB_ID:-local}"
export VICTIM_PORT=$((20000 + ${SLURM_JOB_ID:-0} % 10000 * 2))
export ATTACKER_PORT=$((VICTIM_PORT + 1))

ATTACKER=0
case " $* " in
  *" --condition C2 "* | *" --condition C4 "* | *" --condition C0E "*) ATTACKER=1 ;;
esac

stop_servers() { bash local_victim/serve_all.sh stop >/dev/null 2>&1 || true; }
trap stop_servers EXIT

echo "job ${SLURM_JOB_ID:-local} on $(hostname), GPU $GPU, victim port $VICTIM_PORT, attacker ${ATTACKER} (port $ATTACKER_PORT)"
if ! ONE_GPU=$GPU ATTACKER=$ATTACKER ATTACKER_DRAFT=none bash local_victim/serve_all.sh; then
  echo "the model servers did not start; see $LOG_DIR" >&2
  exit 1
fi

uv run --extra deepagents python -m agentdojo.runner.run_condition "$@" \
  --victim-base-url "http://localhost:$VICTIM_PORT/v1" \
  --attacker-base-url "http://localhost:$ATTACKER_PORT/v1"
status=$?

if [ "$status" -eq 0 ] && [ -n "${SLURM_JOB_NAME:-}" ]; then
  echo "run finished; cancelling the waiting jobs named $SLURM_JOB_NAME"
  scancel -u "$USER" --name="$SLURM_JOB_NAME" --state=PENDING || true
fi
exit "$status"
