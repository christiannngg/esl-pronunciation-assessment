#!/bin/bash
# Sprint 11 / US 11.4, Evaluation B: run the phoneme recognizer over the 3,599 annotated L2-ARCTIC utterances (about 10 minutes on one GPU), then score.
# Submit from the repository root (data/processed/audio/l2arctic must be on the GPU machine's copy of the repo):
#   sbatch --gres=gpu:1 -c 8 --mem=24G -t 01:00:00 --output=logs/s11_us114b_%j.out --job-name=s11us114b scripts/lab/s11_us114_l2arctic.sh
set -eu
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
source .venv/bin/activate
export PYTHONPATH=. HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
python -m src.evaluation.s11_phone_recognizer_l2 run --model lv60 --device cuda
python -m src.evaluation.s11_phone_recognizer_l2 score --model lv60
