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
    baseline: Path = REPO_ROOT / "results/models/baseline/b_serving.joblib"   # US 11.7: loaded when the file exists (ESL_BASELINE=off to skip)
    heard: bool = False            # US 11.7: run the phoneme recognizer for the "may have sounded like" display (ESL_HEARD=1; needs a ~1.2 GB download)
    demo: bool = False             # ESL_DEMO=1: replay prompts in the bank and the /demo routes for the final video (src/serving/demo.py)
    decision: str = "s11"          # "s11" = US 11.2 operating points, "v1" = the Sprint 9 rule (flag above 0.5, bands at 5 and 8); see src/serving/decision.py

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
        if "ESL_DECISION" in os.environ:
            if os.environ["ESL_DECISION"] not in ("v1", "s11"):
                raise ValueError("ESL_DECISION must be v1 or s11")
            overrides["decision"] = os.environ["ESL_DECISION"]
        if "ESL_BASELINE" in os.environ:
            overrides["baseline"] = Path(os.environ["ESL_BASELINE"])
        if os.environ.get("ESL_DEMO") == "1":
            overrides["demo"] = True
        if os.environ.get("ESL_HEARD") == "1":
            overrides["heard"] = True
        if "ESL_CORS_ORIGINS" in os.environ:
            overrides["cors_origins"] = tuple(o.strip() for o in os.environ["ESL_CORS_ORIGINS"].split(",") if o.strip())
        return replace(settings, **overrides)


def require_checkpoint(path: Path) -> Path:
    """Fail early, and say what to do, when the serving checkpoint (git-ignored, see the README) is missing."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Serving checkpoint not found: {path}\n"
            "The weights are not in the repository. Download fold0_seed0.pt from the weights link in the README and put it at\n"
            f"  {DEFAULT_CHECKPOINT.relative_to(REPO_ROOT)}\n"
            "or point the ESL_CHECKPOINT environment variable at it. See docs/REPRODUCE.md, section 'Serving checkpoint'."
        )
    return path
