#!/bin/bash
# Sprint 11 / US 11.5: train the context-head variants `ctx` and `ctxgop` (3 seeds each) on the lab GPU, two lanes on the same card.
# Submit from the repository root (one GPU; the US 11.0 smoke job measured 37 s/epoch alone, 52 s/epoch with two jobs at once, 8 GB each):
#   sbatch --gres=gpu:1 -c 8 --mem=24G -t 03:00:00 --output=logs/s11_us115_%j.out --job-name=s11us115 scripts/lab/s11_us115.sh
# Optional environment: SEEDS="0 1 2" (default), EPOCHS=2 for a smoke run (then tags get the suffix _smoke and nothing real is overwritten).
#
# Lane A:  ctx      seeds 0 1 2                                    -> experiments/results/multitask/s11_ctx
# Lane B:  recognizer GOP of the TRAIN speakers (US 11.4 model, about 10 to 15 minutes), then  ctxgop  seeds 0 1 2   -> .../s11_ctxgop
# The validation / test recognizer files must already exist (results/analysis/s11/us114/lv60__so762_{val,test}__phones.csv.gz, from the US 11.4 job). Finished jobs are
# skipped, so a second submission resumes. The test split is never evaluated by this script (the screen reads validation only).
set -u
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}" || exit 1
source .venv/bin/activate
export SSL_CACHE="${SSL_CACHE:-$HOME/chrisg/ssl_cache}" PYTHONPATH=. OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
SEEDS="${SEEDS:-0 1 2}"
SUF=""; EP=""
if [ -n "${EPOCHS:-}" ]; then SUF="_smoke"; EP="--epochs $EPOCHS --force"; fi
mkdir -p logs
G=results/analysis/s11/us114
for s in val test; do [ -f "$G/lv60__so762_${s}__phones.csv.gz" ] || { echo "missing $G/lv60__so762_${s}__phones.csv.gz (run scripts/lab/s11_us114_so762.sh first)"; exit 1; }; done

lane () {      # lane <variant> <log>
  python -m src.models.multitask run --tag "s11_$1$SUF" --variant "$1" --groups so762 --folds 0 --seeds $SEEDS $EP > "$2" 2>&1
  echo "lane $1 finished rc=$? $(date -u +%T)"
}
echo "start $(date -u +%FT%TZ) host $(hostname) commit $(git rev-parse --short HEAD 2>/dev/null)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits >> logs/s11_us115_gpu.csv 2>/dev/null; sleep 10; done ) &
SAMPLER=$!

lane ctx logs/s11_us115_ctx.log &
A=$!
(
  if [ ! -f "$G/lv60__so762_train__phones.csv.gz" ]; then
    python -m src.evaluation.s11_phone_recognizer_run so762 --split train --model lv60 > logs/s11_us115_gop_train.log 2>&1 || { echo "GOP precompute FAILED (see logs/s11_us115_gop_train.log)"; exit 1; }
  fi
  lane ctxgop logs/s11_us115_ctxgop.log
) &
B=$!
wait $A; wait $B
kill $SAMPLER 2>/dev/null
echo "done $(date -u +%FT%TZ)"
for v in ctx ctxgop; do echo "== $v"; grep -E "^=== |-> best_epoch|^     [a-z_0-9.]+ +val" "logs/s11_us115_$v.log" | tail -n 40; done
