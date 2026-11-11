from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVING_DIR = REPO_ROOT / "serving"
DEFAULT_CHECKPOINT = REPO_ROOT / "results/models/multitask/mt63_gradnorm_a15/so762/fold0_seed0.pt"


@dataclass(frozen=True)
class Settings:
    checkpoint: Path = DEFAULT_CHECKPOINT
    stats: Path = SERVING_DIR / "stats.json"
    prompts: Path = SERVING_DIR / "prompts.json"
    work_dir: Path = SERVING_DIR / "work"
    device: str = "cpu"
    mfa_acoustic_model: str = "english_us_arpa"
    mfa_beam: int = 100
    mfa_retry_beam: int = 400
    mfa_timeout_s: float = 60.0
    ffmpeg_timeout_s: float = 20.0
    min_duration_s: float = 0.8
    max_duration_s: float = 20.0
    max_upload_bytes: int = 8 * 1024 * 1024
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")

    @classmethod
    def from_env(cls) -> Settings:
        settings = cls()
        overrides: dict = {}
        if "ESL_DEVICE" in os.environ:
            overrides["device"] = os.environ["ESL_DEVICE"]
        if "ESL_CHECKPOINT" in os.environ:
            overrides["checkpoint"] = Path(os.environ["ESL_CHECKPOINT"])
        if "ESL_WORK_DIR" in os.environ:
            overrides["work_dir"] = Path(os.environ["ESL_WORK_DIR"])
        if "ESL_CORS_ORIGINS" in os.environ:
            overrides["cors_origins"] = tuple(o.strip() for o in os.environ["ESL_CORS_ORIGINS"].split(",") if o.strip())
        return replace(settings, **overrides)
