#!/bin/bash
# Sprint 11 / US 11.0: time the REAL MT-GN15 recipe (variant gradnorm_a15, SO762 group, fold 0) for a few epochs on the lab GPU, first as one job and
# then as two jobs at once, so the training stories (US 11.5, 11.6) are scheduled on measured numbers instead of guesses.
#
# Submit from the repository root (one GPU, about 30 minutes):
#   sbatch --gres=gpu:1 -c 8 --mem=24G -t 01:00:00 --output=logs/s11_smoke_%j.out --job-name=s11smoke scripts/lab/s11_smoke.sh
# Or run it directly on a machine with the GPU:   bash scripts/lab/s11_smoke.sh
#
# Writes (all under logs/, which is git-ignored):
#   s11_smoke_summary.txt         host, GPU, versions, wall time and peak memory of both runs, and the full-run estimate. Paste its tail into
#                                 docs/sprint11_plan.md, section "Compute log".
#   s11_smoke_single.log / s11_smoke_par{0,1}.log   the training logs (each prints "<s>s/epoch, peak GPU <GB>")
#   s11_smoke_gpu_*.csv           nvidia-smi samples (memory.used MiB, utilisation %) every 5 s
# The jobs use tags s11_smoke_* and --force, so nothing from Sprint 6 or later is overwritten; the files they write are safe to delete.
set -u
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}" || exit 1
source .venv/bin/activate
export SSL_CACHE="${SSL_CACHE:-$HOME/chrisg/ssl_cache}" PYTHONPATH=. OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
mkdir -p logs
EPOCHS="${EPOCHS:-3}"          # epoch 0 trains the head only (encoder frozen), so use at least 3 to see two full fine-tuning epochs
MAX_EPOCHS=15                  # configs/finetune.yaml max_epochs; early stopping may end a real run sooner
SUM=logs/s11_smoke_summary.txt
: > "$SUM"
{
  echo "date:   $(date -u +%FT%TZ)"
  echo "host:   $(hostname)"
  echo "commit: $(git rev-parse --short HEAD 2>/dev/null) $(git branch --show-current 2>/dev/null)"
  echo "gpu:    $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -n 1)"
  python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.version.cuda)"
  echo "epochs timed: $EPOCHS (real runs: up to $MAX_EPOCHS)"
} | tee -a "$SUM"

run () {   # run <tag> <seed> <log>
  python -m src.models.multitask run --tag "$1" --variant gradnorm_a15 --groups so762 --folds 0 --seeds "$2" --epochs "$EPOCHS" --force > "$3" 2>&1
}
sample () { while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits >> "$1" 2>/dev/null; sleep 5; done; }
peak () { cut -d, -f1 "$1" 2>/dev/null | sort -n | tail -n 1; }
perepoch () { grep -h "s/epoch" "$@" | tail -n 1 | sed -E 's/^ *-> //'; }

echo "== one job" | tee -a "$SUM"
: > logs/s11_smoke_gpu_single.csv
sample logs/s11_smoke_gpu_single.csv & sp=$!
t0=$(date +%s); run s11_smoke_single 0 logs/s11_smoke_single.log; rc1=$?; t1=$(date +%s)
kill "$sp" 2>/dev/null; wait "$sp" 2>/dev/null
W1=$((t1 - t0))
echo "single: exit $rc1, wall ${W1}s, peak GPU memory $(peak logs/s11_smoke_gpu_single.csv) MiB" | tee -a "$SUM"
echo "  $(perepoch logs/s11_smoke_single.log)" | tee -a "$SUM"

echo "== two jobs at the same time (seeds 0 and 1)" | tee -a "$SUM"
: > logs/s11_smoke_gpu_par2.csv
sample logs/s11_smoke_gpu_par2.csv & sp=$!
t0=$(date +%s)
run s11_smoke_par0 0 logs/s11_smoke_par0.log & p0=$!
run s11_smoke_par1 1 logs/s11_smoke_par1.log & p1=$!
wait "$p0"; rc2a=$?; wait "$p1"; rc2b=$?
t1=$(date +%s)
kill "$sp" 2>/dev/null; wait "$sp" 2>/dev/null
W2=$((t1 - t0))
echo "two at once: exit $rc2a/$rc2b, wall ${W2}s, peak GPU memory (both jobs) $(peak logs/s11_smoke_gpu_par2.csv) MiB" | tee -a "$SUM"
echo "  $(perepoch logs/s11_smoke_par0.log)" | tee -a "$SUM"
echo "  $(perepoch logs/s11_smoke_par1.log)" | tee -a "$SUM"

# Full-run estimate. fit_s from the log line "(<fit_s>s, <x>s/epoch, peak GPU <g> GB)"; it includes the cheaper head-only epoch 0, so it slightly
# UNDERestimates a real epoch. Run-to-run: seconds for one real seed = s/epoch x MAX_EPOCHS (upper bound; early stopping can shorten it).
S1=$(grep -h "s/epoch" logs/s11_smoke_single.log | tail -n 1 | sed -E 's/.*, ([0-9.]+)s\/epoch.*/\1/')
echo "== estimate" | tee -a "$SUM"
if [ -n "${S1:-}" ] && [ "$rc1" -eq 0 ]; then
  python - "$S1" "$MAX_EPOCHS" "$W1" "$W2" <<'PY' | tee -a "$SUM"
import sys
s_epoch, max_ep, w1, w2 = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
one = s_epoch * max_ep / 3600
print(f"one seed, {max_ep} epochs: about {one:.1f} h (a slight underestimate)")
print(f"3 seeds one after another: about {3 * one:.1f} h")
print(f"two jobs at once took {w2:.0f}s against {w1:.0f}s for one: running two at a time is {'faster' if w2 < 2 * w1 * 0.9 else 'NOT clearly faster'} than running them one after another "
      f"({w2 / (2 * w1):.2f} x the sequential time)")
print("Scheduling rule (docs/sprint11_plan.md US 11.0): run every variant with 3 seeds only if all of them finish by Thu Dec 3, 6 pm across both GPUs; otherwise screen with seed 0 only.")
PY
else
  echo "could not read s/epoch from logs/s11_smoke_single.log (exit $rc1): check the log" | tee -a "$SUM"
fi
exit $(( rc1 != 0 || rc2a != 0 || rc2b != 0 ))
