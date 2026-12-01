from __future__ import annotations

import threading
import time
from typing import Protocol

import numpy as np

from src.serving.audio import AudioPreparer, PreparedAudio
from src.serving.errors import CompareUnavailableError, ScoringError
from src.serving.guard import SentenceFitGuard
from src.serving.prompts import Prompt, PromptBank
from src.serving.schemas import Assessment, Comparison, Decision, PhoneFeedback, SentenceScores, Timings, WordFeedback

SENTENCE_RANGE = (0.0, 10.0)
WORD_RANGE = (0.0, 10.0)
PHONE_RANGE = (0.0, 2.0)


class Aligner(Protocol):
    def align(self, samples: np.ndarray, prompt: Prompt) -> list[dict]: ...


class Recognizer(Protocol):
    def heard(self, samples: np.ndarray, words: list[dict]) -> list[dict]: ...


class Scorer(Protocol):
    def predict(self, samples: np.ndarray, words: list[dict]) -> dict: ...


def clip(value: float, bounds: tuple[float, float]) -> float:
    return min(max(float(value), bounds[0]), bounds[1])


def build_assessment(prompt: Prompt, audio: PreparedAudio, words: list[dict], prediction: dict, timings: Timings) -> Assessment:
    phone_predictions = prediction["phones"]
    word_predictions = prediction["words"]
    if len(word_predictions) != len(words) or len(phone_predictions) != sum(len(word["phones"]) for word in words):
        raise ScoringError("The model output does not match the aligned sentence.")

    sentence = prediction["sentence"]
    next_phone = iter(phone_predictions)
    word_feedback = []
    for word, word_prediction in zip(words, word_predictions):
        phones = [_phone_feedback(phone, next(next_phone)) for phone in word["phones"]]
        word_feedback.append(WordFeedback(
            text=word["word"], start=word["start"], end=word["end"],
            accuracy=clip(word_prediction["word_accuracy"], WORD_RANGE), phones=phones,
        ))
    return Assessment(
        prompt_id=prompt.id,
        duration_s=round(audio.duration_s, 3),
        sentence=SentenceScores(**{name: clip(sentence[f"sent_{name}"], SENTENCE_RANGE) for name in SentenceScores.model_fields}),
        words=word_feedback,
        warnings=list(audio.warnings),
        timings=timings,
    )


def _phone_feedback(phone: dict, prediction: dict) -> PhoneFeedback:
    return PhoneFeedback(
        phone=phone["phone"], start=phone["start"], end=phone["end"],
        score=clip(prediction["phone_score"], PHONE_RANGE),
        mispronunciation_probability=prediction["mispron_prob"],
        flagged=prediction["mispron"],
    )


class AssessmentService:
    def __init__(self, bank: PromptBank, audio: AudioPreparer, aligner: Aligner, scorer: Scorer, model_label: str, guard: SentenceFitGuard | None = None, decision: Decision | None = None, baseline: Scorer | None = None, recognizer: Recognizer | None = None):
        self._bank = bank
        self._audio = audio
        self._aligner = aligner
        self._scorer = scorer
        self._guard = guard
        self._decision = decision
        self._baseline = baseline
        self._recognizer = recognizer
        self._lock = threading.Lock()
        self.model_label = model_label

    def prompts(self) -> list[Prompt]:
        return list(self._bank)

    @property
    def can_compare(self) -> bool:
        return self._baseline is not None

    def assess(self, payload: bytes, prompt_id: str, compare: str | None = None) -> Assessment:
        if compare not in (None, "baseline"):
            raise CompareUnavailableError(f"Unknown comparison {compare!r}; the only one available is 'baseline'.")
        if compare == "baseline" and self._baseline is None:
            raise CompareUnavailableError("The traditional-feature baseline is not loaded on this server (build it with python -m src.models.baseline_serving_fit).")
        prompt = self._bank.get(prompt_id)
        started = time.perf_counter()
        audio = self._audio.prepare(payload)
        decoded = time.perf_counter()
        with self._lock:
            words = self._aligner.align(audio.samples, prompt)
            aligned = time.perf_counter()
            prediction = self._scorer.predict(audio.samples, words)
            baseline_prediction = self._baseline.predict(audio.samples, words) if compare == "baseline" else None
            heard = self._recognizer.heard(audio.samples, words) if self._recognizer else None
        scored = time.perf_counter()
        timings = Timings(decode_s=round(decoded - started, 3), align_s=round(aligned - decoded, 3), score_s=round(scored - aligned, 3))
        assessment = build_assessment(prompt, audio, words, prediction, timings)
        assessment.decision = self._decision
        if heard is not None:
            add_heard(assessment, heard)
        if baseline_prediction is not None:
            other = build_assessment(prompt, audio, words, baseline_prediction, timings)
            assessment.baseline = Comparison(label=getattr(self._baseline, "label", "traditional features"), sentence=other.sentence, words=other.words)
        if self._guard:
            assessment.warnings.extend(self._guard.warnings(words, audio.duration_s))
        return assessment


def add_heard(assessment: Assessment, heard: list[dict]) -> None:
    """Attach the recognizer's per-phone outcome. A length mismatch (it should not happen) leaves the assessment without it rather than failing the request."""
    phones = [p for w in assessment.words for p in w.phones]
    if len(heard) != len(phones):
        return
    for phone, h in zip(phones, heard):
        phone.heard_outcome = h["outcome"]
        phone.heard = h["heard"] if h["outcome"] == "substitution" and h["heard"] != "<unk>" else None   # an unmapped token is "a different sound", not a symbol
