from __future__ import annotations

import json

from src.serving.assessment import AssessmentService
from src.serving.guard import SentenceFitGuard
from src.serving.audio import AudioPreparer
from src.serving.mfa_runner import MfaAligner
from src.serving.prompts import PromptBank
from src.serving.settings import Settings, require_checkpoint


def build_service(settings: Settings) -> AssessmentService:
    require_checkpoint(settings.checkpoint)             # before the encoder download / load, so the message is the first thing seen
    from src.serving.model import PronunciationModel

    bank = PromptBank.from_file(settings.prompts)
    model = PronunciationModel(settings.checkpoint, settings.stats, settings.device, settings.decision)
    source = json.loads(settings.stats.read_text())["source"]
    return AssessmentService(
        bank=bank,
        audio=AudioPreparer(settings),
        aligner=MfaAligner(bank, settings),
        scorer=model,
        model_label=f"{source['tag']} ({settings.checkpoint.stem})",
        guard=SentenceFitGuard(),
        decision=model.decision,
    )
