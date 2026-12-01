"""US 11.7: serve the traditional-feature baseline (B) next to the pretrained model.

B is what Sprints 3 and 8 call "B": scikit-learn models on MFCC statistics per sentence / word / phone, plus pitch, energy and pause features at sentence
and word level (src/models/baseline_serving_fit.py fits and saves the bundle). This module loads that bundle and returns the same prediction dictionary as
`PronunciationModel.predict`, so `build_assessment` renders both systems with the same code.

The bundle is a joblib file (git-ignored; it holds random forests). Build it once:
    python -m src.models.baseline_serving_fit
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.serving import baseline_features as BF
from src.serving.errors import ConfigurationError, ScoringError

DEFAULT_BUNDLE = Path(__file__).resolve().parents[2] / "results" / "models" / "baseline" / "b_serving.joblib"
SENTENCE_HEADS = ("sent_accuracy", "sent_fluency", "sent_prosodic", "sent_total")


def load_bundle(path: Path = DEFAULT_BUNDLE) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ConfigurationError(f"Baseline bundle not found: {path}. Build it with: python -m src.models.baseline_serving_fit")
    import joblib
    return joblib.load(path)


class BaselineScorer:
    """Scores a recording with the saved baseline models. ``predict(samples, words)`` has the shape `build_assessment` expects."""

    def __init__(self, bundle: dict | Path | None = None, tracks=BF.prosody_tracks):
        self.bundle = bundle if isinstance(bundle, dict) else load_bundle(bundle or DEFAULT_BUNDLE)
        self._tracks = tracks
        self.label = self.bundle.get("label", "traditional features (MFCC + prosody)")
        self.phone_threshold = float(self.bundle.get("phone_threshold", 0.5))

    def _check(self, X: np.ndarray, name: str) -> np.ndarray:
        want = self.bundle["n_features"][name]
        if X.shape[1] != want:
            raise ScoringError(f"Baseline feature mismatch for {name}: built {X.shape[1]} columns, the saved model expects {want}.")
        return X

    def predict(self, samples: np.ndarray, words: list[dict]) -> dict:
        F, T = self._tracks(samples)
        sm, sp = BF.sentence_row(F, T, words)
        Xs = self._check(np.hstack([sm, sp])[None], "sentence")
        wm, wp = BF.word_rows(F, T, words)
        Xw = self._check(np.hstack([wm, wp]), "word")
        pm, _ = BF.phone_rows(F, T, words)
        Xp = self._check(pm, "phone")
        b = self.bundle
        score = b["phone_score"].predict(Xp)
        prob = b["phone_mispron"].predict_proba(Xp)[:, list(b["phone_mispron"].classes_).index(1)]
        return {
            "sentence": {n: float(b["sentence"][n].predict(Xs)[0]) for n in SENTENCE_HEADS},
            "words": [{"word_accuracy": float(v)} for v in b["word"].predict(Xw)],
            "phones": [{"phone_score": float(s), "mispron_prob": float(p), "mispron": bool(p > self.phone_threshold)} for s, p in zip(score, prob)],
        }
