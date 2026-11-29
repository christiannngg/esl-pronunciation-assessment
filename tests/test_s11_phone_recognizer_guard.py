import numpy as np
import pandas as pd

from src.evaluation import s11_phone_recognizer_guard as G


def test_wilson_bounds():
    lo, hi = G.wilson(5, 10)
    assert 0.2 < lo < 0.5 < hi < 0.8
    assert np.isnan(G.wilson(0, 0)[0])


def test_pair_table_and_threshold():
    sel = pd.DataFrame({"prompt_id": ["m01", "m02"], "utt_id": ["0001", "0002"]})
    canon = {"1": ["A", "B", "C", "D"], "2": ["X", "Y", "Z", "W"]}
    heard = {"1": ["A", "B", "C", "D"], "2": ["X", "Y", "Z", "W"]}
    feats = pd.DataFrame({"utt_id": ["0001", "0001", "0002"], "prompt_id": ["m01", "m02", "m02"], "kind": ["matched", "mismatched", "matched"], "status": ["aligned"] * 3,
                          "min_phone_frac": [0.0, 0.9, 0.0]})
    d = G.pair_table(feats, sel, heard, {k: v for k, v in canon.items()})
    assert list(d.per) == [0.0, 1.0, 0.0]
    assert G.choose_threshold(d) == 0.0


def test_decide_rule():
    s = pd.DataFrame([{"system": a, "rate": r, "value": v} for a, r, v in [("guard", "catch_rate", 0.9), ("guard", "false_alarm_rate", 0.1), ("per", "catch_rate", 0.95),
                      ("per", "false_alarm_rate", 0.1), ("either", "catch_rate", 0.99), ("either", "false_alarm_rate", 0.15)]])
    d = G.decide(s)
    assert d["per"]["adopt"] is True and d["either"]["adopt"] is False


def test_summarize_counts():
    d = pd.DataFrame({"kind": ["matched"] * 4 + ["mismatched"] * 4, "status": ["aligned"] * 8, "min_phone_frac": [0.0] * 4 + [0.5] * 4, "per": [0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.1]})
    s = G.summarize(d, 0.5)
    g = s[(s.system == "guard") & (s.rate == "catch_rate")].iloc[0]
    p = s[(s.system == "per") & (s.rate == "false_alarm_rate")].iloc[0]
    assert g.flagged == 4 and p.flagged == 1
