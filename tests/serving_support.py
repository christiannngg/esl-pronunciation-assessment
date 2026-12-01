"""Test doubles and builders shared by the serving tests."""
from __future__ import annotations

import io
import threading
import time

import numpy as np
import soundfile as sf

from src.serving.assessment import AssessmentService
from src.serving.audio import AudioPreparer
from src.serving.prompts import Prompt, PromptBank
from src.serving.settings import Settings

SAMPLE_RATE = 16_000
PHONE_SECONDS = 0.1
FIRST_ONSET_S = 0.2


def noise(seconds: float, amplitude: float = 0.3, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (amplitude * rng.standard_normal(int(seconds * SAMPLE_RATE))).clip(-1, 1).astype(np.float32)


def wav_bytes(samples: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, samples, SAMPLE_RATE, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


def aligned_words(prompt: Prompt) -> list[dict]:
    words, clock = [], FIRST_ONSET_S
    for word in prompt.words:
        phones = []
        for phone in word.phones:
            phones.append({"phone": phone.rstrip("012"), "start": clock, "end": clock + PHONE_SECONDS})
            clock += PHONE_SECONDS
        words.append({"word": word.text, "start": phones[0]["start"], "end": phones[-1]["end"], "phones": phones})
    return words


def textgrid_for(prompt: Prompt, word_override: dict[int, str] | None = None) -> str:
    words = aligned_words(prompt)
    word_rows = [
        (w["start"], w["end"], (word_override or {}).get(i, prompt.words[i].token)) for i, w in enumerate(words)
    ]
    phone_rows = [(p["start"], p["end"], label) for w, pw in zip(words, prompt.words) for p, label in zip(w["phones"], pw.phones)]
    end = phone_rows[-1][1] + FIRST_ONSET_S
    return "\n".join([
        'File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0", f"xmax = {end}", "tiers? <exists>", "size = 2", "item []:",
        _tier(1, "words", word_rows, end), _tier(2, "phones", phone_rows, end), "",
    ])


def _tier(index: int, name: str, rows: list[tuple], end: float) -> str:
    lines = [f"    item [{index}]:", '        class = "IntervalTier"', f'        name = "{name}"', "        xmin = 0", f"        xmax = {end}",
             f"        intervals: size = {len(rows)}"]
    for number, (start, stop, text) in enumerate(rows, start=1):
        lines += [f"        intervals [{number}]:", f"            xmin = {start}", f"            xmax = {stop}", f'            text = "{text}"']
    return "\n".join(lines)


class FakeAligner:
    def __init__(self, delay_s: float = 0.0):
        self.calls: list[str] = []
        self._delay_s = delay_s
        self._active = 0
        self.max_active = 0
        self._guard = threading.Lock()

    def align(self, samples: np.ndarray, prompt: Prompt) -> list[dict]:
        with self._guard:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
        time.sleep(self._delay_s)
        with self._guard:
            self._active -= 1
        self.calls.append(prompt.id)
        return aligned_words(prompt)


class FakeScorer:
    def __init__(self):
        self.calls = 0

    def predict(self, samples: np.ndarray, words: list[dict]) -> dict:
        self.calls += 1
        phone_count = sum(len(word["phones"]) for word in words)
        return {
            "sentence": {"sent_accuracy": 7.0, "sent_fluency": 6.5, "sent_prosodic": 6.0, "sent_total": 10.4},
            "words": [{"word_accuracy": -0.5 if i == 0 else 8.0} for i in range(len(words))],
            "phones": [
                {"phone_score": 2.3 if i == 0 else 1.5, "mispron_prob": 0.9 if i == 1 else 0.1, "mispron": i == 1}
                for i in range(phone_count)
            ],
        }


def fixed_decoder(samples: np.ndarray):
    return lambda payload: samples


class FakeBaseline(FakeScorer):
    """A second scorer with visibly different numbers, so a test can tell the two columns apart."""
    label = "fake baseline"

    def predict(self, samples: np.ndarray, words: list[dict]) -> dict:
        out = super().predict(samples, words)
        out["sentence"] = {"sent_accuracy": 5.0, "sent_fluency": 5.5, "sent_prosodic": 5.2, "sent_total": 5.1}
        out["words"] = [{"word_accuracy": 6.0} for _ in words]
        out["phones"] = [{"phone_score": 1.0, "mispron_prob": 0.4, "mispron": False} for _ in out["phones"]]
        return out


class FakeRecognizer:
    """Hears the second phone of the first word as another sound, deletes the third, everything else as expected."""

    def heard(self, samples: np.ndarray, words: list[dict]) -> list[dict]:
        n = sum(len(w["phones"]) for w in words)
        return [{"outcome": "substitution", "heard": "D"} if i == 1 else {"outcome": "deletion", "heard": None} if i == 2 else {"outcome": "match", "heard": "X"} for i in range(n)]


def make_service(samples: np.ndarray | None = None, decoder=None, aligner=None, scorer=None, settings: Settings | None = None, baseline=None, recognizer=None) -> AssessmentService:
    settings = settings or Settings()
    bank = PromptBank.from_file(settings.prompts)
    decoder = decoder or fixed_decoder(noise(2.0) if samples is None else samples)
    return AssessmentService(bank, AudioPreparer(settings, decoder), aligner or FakeAligner(), scorer or FakeScorer(), "fake-model", baseline=baseline, recognizer=recognizer)
