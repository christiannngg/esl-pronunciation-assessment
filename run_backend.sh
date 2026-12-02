#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
# The baseline (librosa/numba + scikit-learn forests) and torch share one process; on macOS their OpenMP runtimes can deadlock.
# One thread each is how every component was timed (docs/us91_backend.md) and is plenty for one clip.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-1}" KMP_DUPLICATE_LIB_OK="${KMP_DUPLICATE_LIB_OK:-TRUE}"
exec python -m uvicorn --factory src.serving.api:create_app --host 127.0.0.1 --port "${PORT:-8000}"
