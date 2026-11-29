import numpy as np
import pandas as pd

from src.evaluation import s11_phone_recognizer_planted as P
from src.features import phone_recognizer as PR


def _rows():
    return [{"word": "the", "canon": "DH"}, {"word": "the", "canon": "AH"}, {"word": "very", "canon": "V"}]


def test_target_index_first_match_in_word():
    assert P.target_index(_rows(), "the", "DH") == 0
    assert P.target_index(_rows(), "very", "V") == 2
    assert P.target_index(_rows(), "very", "DH") is None
    assert P.target_index(_rows(), "missing", "V") is None


def test_summarize_counts():
    reads = pd.DataFrame({"read": ["a", "b"], "sub": ["s1", "s1"], "condition": ["planted", "normal"],
                          "target_mt_flag": [True, False], "target_mismatch": [1, 0], "target_heard_planted": [1, 0], "target_fusion_flag": [True, False]})
    ph = pd.DataFrame({"read": ["a", "a", "b", "b"], "is_target": [True, False, True, False], "canon": ["DH", "AH", "DH", "AH"],
                       "mismatch": [1, 0, 0, 1], "fusion_flag": [True, False, False, True], "mt_flag": [True, True, False, False]})
    s = P.summarize(ph, reads)
    row = s[(s["sub"] == "s1") & (s.condition == "planted")].iloc[0]
    assert row.reads == 1 and row.target_fusion == 1 and row.control_fusion == 0 and row.control_mt == 1
    al = s[(s["sub"] == "all") & (s.condition == "normal")].iloc[0]
    assert al.control_mismatch == 1 and al.control_fusion == 1


def test_fusion_from_decision_matches_manual():
    fu = {"scaler_mean": [0, 0, 0], "scaler_scale": [1, 1, 1], "coef": [1.0, 0.0, 2.0], "intercept": -1.0, "gop_fill": 0.0, "threshold": 0.5}
    s, f = PR.fusion_from_decision(fu, np.array([0.5, 0.5]), np.array([np.nan, -1.0]), np.array([0, 1]))
    assert np.allclose(s, [1 / (1 + np.exp(1.0)), 1 / (1 + np.exp(-1.0))]) and list(f) == [False, True]
