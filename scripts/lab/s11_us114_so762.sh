#!/bin/bash
# Sprint 11 / US 11.4: run the pretrained phoneme recognizer over the SpeechOcean762 validation and test splits (about 10 to 20 minutes on one GPU).
# Submit from the repository root:
#   sbatch --gres=gpu:1 -c 8 --mem=24G -t 02:00:00 --output=logs/s11_us114_%j.out --job-name=s11us114 scripts/lab/s11_us114_so762.sh
# Needs network access to huggingface.co for the first download of the model (about 1.2 GB). If the compute node has none, run the `coverage` line once on the login node first
# (it downloads the model files into ~/.cache/huggingface), then submit this job.
set -eu
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
source .venv/bin/activate
export PYTHONPATH=. HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
python -m src.evaluation.s11_phone_recognizer_run coverage --model lv60
python -m src.evaluation.s11_phone_recognizer_run so762 --split val --model lv60
python -m src.evaluation.s11_phone_recognizer_run so762 --split test --model lv60
python -m src.evaluation.s11_phone_recognizer_eval select --model lv60
