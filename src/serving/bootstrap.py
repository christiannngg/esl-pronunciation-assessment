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

    if settings.demo:
        from src.serving.demo import merged_bank

        bank = merged_bank(settings.prompts)
    else:
        bank = PromptBank.from_file(settings.prompts)
    model = PronunciationModel(settings.checkpoint, settings.stats, settings.device, settings.decision)
    baseline = None
    if settings.baseline.is_file() and str(settings.baseline) != "off":
        from src.serving.baseline import BaselineScorer
        baseline = BaselineScorer(settings.baseline)
    recognizer = None
    if settings.heard:
        from src.serving.heard import HeardRecognizer
        recognizer = HeardRecognizer(settings.device)
    source = json.loads(settings.stats.read_text())["source"]
    return AssessmentService(
        bank=bank,
        audio=AudioPreparer(settings),
        aligner=_aligner(bank, settings),
        scorer=model,
        model_label=f"{source['tag']} ({settings.checkpoint.stem})",
        guard=SentenceFitGuard(),
        decision=model.decision,
        baseline=baseline,
        recognizer=recognizer,
    )


def _aligner(bank: PromptBank, settings: Settings) -> MfaAligner:
    aligner = MfaAligner(bank, settings)
    if settings.demo:
        from src.serving.demo import content_named_dictionary

        content_named_dictionary(aligner, bank, settings.work_dir)
    return aligner
