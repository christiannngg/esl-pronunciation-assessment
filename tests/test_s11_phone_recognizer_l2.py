import numpy as np
import pandas as pd

from src.evaluation import s11_phone_recognizer_l2 as L


def test_predict_slots():
    r = L.predict_utterance(["correct", "substitution", "correct"], ["A", "B", "C"], ["A", "X", "C"])
    assert r["pred"] == ["correct", "substitution", "correct"] and r["heard"][1] == "X" and r["unscored_insertions"] == 0
    r = L.predict_utterance(["correct", "deletion", "correct"], ["A", "B", "C"], ["A", "C"])
    assert r["pred"] == ["correct", "deletion", "correct"]


def test_predict_addition_and_unscored():
    # recognizer hears an extra Q before B; annotation has one addition unit in that gap
    r = L.predict_utterance(["correct", "addition", "correct"], ["A", "B"], ["A", "Q", "B"])
    assert r["pred"] == ["correct", "addition", "correct"] and r["unscored_insertions"] == 0
    # no addition unit, one insertion -> unscored; an addition unit with no insertion -> predicted correct
    r2 = L.predict_utterance(["correct", "correct"], ["A", "B"], ["A", "Q", "B"])
    assert r2["unscored_insertions"] == 1
    r3 = L.predict_utterance(["correct", "addition", "correct"], ["A", "B"], ["A", "B"])
    assert r3["pred"][1] == "correct"


def test_two_additions_one_insertion():
    r = L.predict_utterance(["addition", "addition", "correct"], ["A"], ["Q", "A"])
    assert r["pred"] == ["addition", "correct", "correct"]


def test_confusion_and_macro_f1():
    y = np.array(["correct", "substitution", "deletion", "addition"])
    cm = L.confusion(y, y)
    assert L.macro_f1_cm(cm) == 1.0
    assert L.confusion(y, np.array(["correct"] * 4))[:, 0].tolist() == [1, 1, 1, 1]
    assert L.macro_f1_cm(L.confusion(y, np.array(["correct"] * 4))) < 0.25


def test_score_and_summarize():
    units = pd.DataFrame({"utt_id": ["u"] * 4, "phone_idx": [1, 2, 3, 4], "speaker": ["S"] * 4, "fold": [0] * 4, "error_class": ["correct", "substitution", "correct", "deletion"],
                          "cpl_base": ["A", "B", "C", "D"], "ppl_base": [None, "X", None, None]})
    u, un = L.score(units, {"u": ["A", "X", "C"]})
    assert list(u.pred) == ["correct", "substitution", "correct", "deletion"]
    pc, dec = L.summarize(u, un)
    assert dec["macro_f1_pooled"] > 0 and dec["heard_equals_perceived_share"] == 1.0
