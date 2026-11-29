import numpy as np
import pandas as pd
import pytest

from src.evaluation import s11_phone_recognizer_align as A


def _peaky(T, C, plan, blank=0):
    lp = np.full((T, C), np.log(1e-4))
    for t in range(T):
        lp[t, blank] = np.log(0.9)
    for t, tok in plan.items():
        lp[t, blank] = np.log(1e-4)
        lp[t, tok] = np.log(0.9)
    return lp


def test_force_align_recovers_spikes():
    lp = _peaky(12, 4, {2: 1, 3: 1, 6: 2, 9: 3})
    spans = A.ctc_force_align(lp, [1, 2, 3], blank=0)
    assert spans[0][0] <= 2 and 2 <= spans[0][1] <= 3
    assert spans[1][0] <= 6 <= spans[1][1]
    assert spans[2][0] <= 9 <= spans[2][1]
    assert spans[0][1] < spans[1][0] < spans[2][0]


def test_force_align_repeated_token_needs_blank():
    lp = _peaky(8, 3, {1: 1, 5: 1})
    spans = A.ctc_force_align(lp, [1, 1], blank=0)
    assert spans[0][1] < spans[1][0]


def test_force_align_too_short():
    with pytest.raises(ValueError):
        A.ctc_force_align(_peaky(2, 3, {}), [1, 2, 1], blank=0)


def test_disagreement():
    assert A.disagreement(0.5, 0.4, 0.6) == 0
    assert A.disagreement(0.2, 0.4, 0.6) == pytest.approx(0.2)
    assert A.disagreement(0.9, 0.4, 0.6) == pytest.approx(0.3)


def test_token_for_phones_prefers_mass():
    post = np.array([[0.1, 0.1, 0.8], [0.1, 0.1, 0.8]])
    assert A.token_for_phones(post, {"A": [1, 2], "B": []}, ["A", "B"]) == [2, None]


def test_clip_table_and_decide():
    ph = pd.DataFrame({"utt": ["a", "a", "b", "b", "bad", "bad"], "canon": ["X"] * 6, "d": [0.0, 0.05, 0.4, 0.1, 0.9, 0.0]})
    s9 = pd.DataFrame({"utt": ["a", "b", "bad"], "max_boundary_ms": [10, 400, 980], "flags_changed": [0, 0, 7]})
    c = A.clip_table(ph, s9, known_bad="bad")
    assert list(c.utt) == ["bad", "b", "a"] and list(c.flagged) == [True, True, False]
    d = A.decide(c)
    assert d["false_alarms"] == 1 and d["known_bad_flagged"] is True and d["adopt_warning"] is True
