#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
exec python -m uvicorn --factory src.serving.api:create_app --host 127.0.0.1 --port "${PORT:-8000}"
