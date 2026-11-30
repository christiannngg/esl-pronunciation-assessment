#!/bin/bash
# Sprint 11 / US 11.5, post-hoc candidate: the word / phone block only (no sentence heads), with and without the context head + recognizer GOP. 3 seeds each, two lanes.
#   sbatch --gres=gpu:1 -c 8 --mem=24G -t 02:00:00 --output=logs/s11_us115wp_%j.out --job-name=s11us115wp scripts/lab/s11_us115_wp.sh
# Lane A: ctxgop_wp (the candidate)   Lane B: wp (ablation: same three heads and recipe, NO context head)   -> experiments/results/multitask/s11_{ctxgop_wp,wp}
# Needs results/analysis/s11/us114/lv60__so762_{train,val,test}__phones.csv.gz (all three exist after the US 11.5 job). EPOCHS=2 = smoke (tags get the suffix _smoke).
set -u
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}" || exit 1
source .venv/bin/activate
export SSL_CACHE="${SSL_CACHE:-$HOME/chrisg/ssl_cache}" PYTHONPATH=. OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
SEEDS="${SEEDS:-0 1 2}"
SUF=""; EP=""
if [ -n "${EPOCHS:-}" ]; then SUF="_smoke"; EP="--epochs $EPOCHS --force"; fi
mkdir -p logs
G=results/analysis/s11/us114
for s in train val test; do [ -f "$G/lv60__so762_${s}__phones.csv.gz" ] || { echo "missing $G/lv60__so762_${s}__phones.csv.gz"; exit 1; }; done
lane () {
  python -m src.models.multitask run --tag "s11_$1$SUF" --variant "$1" --groups so762 --folds 0 --seeds $SEEDS $EP > "logs/s11_us115wp_$1.log" 2>&1
  echo "lane $1 finished rc=$? $(date -u +%T)"
}
echo "start $(date -u +%FT%TZ) host $(hostname) commit $(git rev-parse --short HEAD 2>/dev/null)"
lane ctxgop_wp &
A=$!
lane wp &
B=$!
wait $A; wait $B
echo "done $(date -u +%FT%TZ)"
for v in ctxgop_wp wp; do echo "== $v"; grep -E "^=== |-> best_epoch|^     [a-z_0-9.]+ +val" "logs/s11_us115wp_$v.log" | tail -n 30; done
