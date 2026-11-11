"""End-to-end check with the real model, MFA and ffmpeg on held-out SO762 recordings."""
import shutil

import pytest

from src.serving.prompts import PromptBank
from src.serving.settings import REPO_ROOT, Settings

AUDIO_DIR = REPO_ROOT / "data" / "processed" / "audio" / "so762"
SOURCE_PREFIX = "SO762 utt "


def missing_requirement() -> str | None:
    settings = Settings()
    for tool in ("mfa", "ffmpeg"):
        if shutil.which(tool) is None:
            return f"{tool} is not installed"
    if not settings.checkpoint.exists():
        return "model checkpoint is missing"
    if not AUDIO_DIR.exists():
        return "SO762 audio is missing"
    try:
        import torch  # noqa: F401
    except ImportError:
        return "torch is not installed"
    return None


pytestmark = pytest.mark.skipif(missing_requirement() is not None, reason=missing_requirement() or "")


@pytest.fixture(scope="module")
def service():
    from src.serving.bootstrap import build_service

    return build_service(Settings())


@pytest.mark.parametrize("prompt_id", ["p04", "p05", "p07", "p08", "p13", "p14", "p15"])
def test_held_out_recordings_get_complete_feedback(service, prompt_id):
    prompt = PromptBank.from_file(Settings().prompts).get(prompt_id)
    utterance = prompt_source(prompt_id)
    payload = (AUDIO_DIR / f"{utterance}.wav").read_bytes()

    result = service.assess(payload, prompt_id)

    assert [w.text for w in result.words] == [w.text for w in prompt.words]
    assert 0.0 <= result.sentence.total <= 10.0
    assert all(0.0 <= w.accuracy <= 10.0 for w in result.words)
    assert all(0.0 <= p.score <= 2.0 for w in result.words for p in w.phones)


def prompt_source(prompt_id: str) -> str:
    import json

    entries = json.loads(Settings().prompts.read_text())
    source = next(e["source"] for e in entries if e["id"] == prompt_id)
    return source.removeprefix(SOURCE_PREFIX)
