"""
Sentence-fit guard (Sprint 10): a warning when the aligned recording does not look like the sentence on screen.

A forced aligner is given the text and fits it to the audio, so a recording of a different sentence usually still aligns and the app returns
normal-looking scores. This module reads simple features off the alignment that is already computed (no extra model, no extra aligner run) and
raises the warning code ``poor_sentence_fit`` when a rule fires. The rule was chosen on one set of clips and is checked, unchanged, on a second set
in ``python -m src.serving.mismatch_check`` (see docs/us92_no_participants.md).

It is a heuristic with a measured false-alarm rate, not a check of what was said.
"""
from __future__ import annotations

from dataclasses import dataclass

POOR_FIT = "poor_sentence_fit"
MIN_PHONE_S = 0.031                      # MFA's frame step is 10 ms and its shortest phone is 3 frames


@dataclass(frozen=True)
class Rule:
    feature: str
    direction: str                       # "high": fires when the feature is >= threshold, "low": when it is <= threshold
    threshold: float

    def fires(self, features: dict[str, float]) -> bool:
        value = features[self.feature]
        return value >= self.threshold if self.direction == "high" else value <= self.threshold


# Filled in from results/tables/serving/mismatch_summary.csv after the calibration run.
DEFAULT_RULES: tuple[Rule, ...] = (Rule("min_phone_frac", "high", 0.2173),)   # 5/23 of a sentence's phones at the 30 ms floor; fixed on the calibration set


def alignment_features(words: list[dict], audio_duration_s: float) -> dict[str, float]:
    """Features of one alignment: ``words`` as returned by the aligner ({"word", "start", "end", "phones": [{"phone","start","end"}]})."""
    phones = [p for w in words for p in w["phones"]]
    durations = [p["end"] - p["start"] for p in phones]
    span = max(words[-1]["end"] - words[0]["start"], 1e-6)
    gaps = sum(max(b["start"] - a["end"], 0.0) for a, b in zip(words, words[1:]))
    word_s = [w["end"] - w["start"] for w in words]
    return {
        "min_phone_frac": sum(d <= MIN_PHONE_S for d in durations) / len(durations),
        "phones_per_s": len(phones) / span,
        "coverage": span / max(audio_duration_s, 1e-6),
        "gap_frac": gaps / span,
        "max_phone_s": max(durations),
        "max_word_s": max(word_s),
        "mean_phone_s": sum(durations) / len(durations),
    }


FEATURES = tuple(alignment_features([{"word": "a", "start": 0, "end": 1, "phones": [{"phone": "AH", "start": 0, "end": 1}]}], 1.0))


class SentenceFitGuard:
    def __init__(self, rules: tuple[Rule, ...] = DEFAULT_RULES):
        self._rules = rules

    def warnings(self, words: list[dict], audio_duration_s: float) -> list[str]:
        if not self._rules or not words:
            return []
        features = alignment_features(words, audio_duration_s)
        return [POOR_FIT] if any(rule.fires(features) for rule in self._rules) else []
