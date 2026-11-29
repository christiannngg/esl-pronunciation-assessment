from src.serving.guard import POOR_FIT, Rule, SentenceFitGuard, alignment_features
from src.serving.mismatch_check import analyze, auc
import numpy as np
import pandas as pd


def _words(phone_s=0.1, n_words=3, gap=0.0):
    words, t = [], 0.5
    for i in range(n_words):
        phones = [{"phone": "AH", "start": t + j * phone_s, "end": t + (j + 1) * phone_s} for j in range(3)]
        words.append({"word": f"w{i}", "start": phones[0]["start"], "end": phones[-1]["end"], "phones": phones})
        t = words[-1]["end"] + gap
    return words


def test_features_of_a_regular_alignment():
    f = alignment_features(_words(), audio_duration_s=2.0)
    assert f["min_phone_frac"] == 0
    assert abs(f["phones_per_s"] - 10.0) < 1e-6
    assert abs(f["coverage"] - 0.9 / 2.0) < 1e-6
    assert f["gap_frac"] == 0


def test_squeezed_alignment_has_many_minimum_length_phones():
    assert alignment_features(_words(phone_s=0.03), 2.0)["min_phone_frac"] == 1.0


def test_guard_is_silent_without_rules_and_fires_with_one():
    squeezed = _words(phone_s=0.03)
    assert SentenceFitGuard(()).warnings(squeezed, 2.0) == []
    assert SentenceFitGuard((Rule("min_phone_frac", "high", 0.5),)).warnings(squeezed, 2.0) == [POOR_FIT]
    assert SentenceFitGuard((Rule("min_phone_frac", "high", 0.5),)).warnings(_words(), 2.0) == []


def test_auc_and_analysis_direction():
    assert auc(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 1.0
    base = {"status": "aligned", **{f: 0.0 for f in alignment_features(_words(), 2.0)}}
    rows = [{**base, "kind": "matched", "min_phone_frac": 0.1 * i} for i in range(10)] + [{**base, "kind": "mismatched", "min_phone_frac": 1 + 0.1 * i} for i in range(10)]
    summary = analyze(pd.DataFrame(rows)).set_index("feature")
    assert summary.loc["min_phone_frac", "direction"] == "high"
    assert summary.loc["min_phone_frac", "mismatched_flagged"] == 1.0


class _AlwaysWarns:
    def warnings(self, words, audio_duration_s):
        return [POOR_FIT]


def test_service_adds_the_guard_warning_and_stays_silent_without_a_guard():
    from tests.serving_support import make_service

    service = make_service()
    assert POOR_FIT not in service.assess(b"x", "p01").warnings
    service._guard = _AlwaysWarns()
    assert POOR_FIT in service.assess(b"x", "p01").warnings
