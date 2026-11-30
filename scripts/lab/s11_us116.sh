#!/bin/bash
# Sprint 11 / US 11.6: concordance-correlation loss (L = MSE + 0.5 (1 - CCC) on word_accuracy and phone_score), 3 seeds, two lanes on one card.
#   sbatch --gres=gpu:1 -c 8 --mem=24G -t 03:00:00 --output=logs/s11_us116_%j.out --job-name=s11us116 scripts/lab/s11_us116.sh
# Lane A: ccc (MT-GN15 recipe, seven heads; the plan's base+ccc)     Lane B: ctxgop_wp_ccc (the US 11.5 post-hoc composite recipe + CCC)
# Matched references already exist: mt63_gradnorm_a15 and s11_ctxgop_wp. EPOCHS=2 = smoke (tags get the suffix _smoke).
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
  python -m src.models.multitask run --tag "s11_$1$SUF" --variant "$1" --groups so762 --folds 0 --seeds $SEEDS $EP > "logs/s11_us116_$1.log" 2>&1
  echo "lane $1 finished rc=$? $(date -u +%T)"
}
echo "start $(date -u +%FT%TZ) host $(hostname) commit $(git rev-parse --short HEAD 2>/dev/null)"
lane ccc &
A=$!
lane ctxgop_wp_ccc &
B=$!
wait $A; wait $B
echo "done $(date -u +%FT%TZ)"
for v in ccc ctxgop_wp_ccc; do echo "== $v"; grep -E "^=== |-> best_epoch|^     [a-z_0-9.]+ +val" "logs/s11_us116_$v.log" | tail -n 40; done
