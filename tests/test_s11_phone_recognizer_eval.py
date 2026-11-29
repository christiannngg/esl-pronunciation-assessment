import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation import s11_phone_recognizer_eval as E


def _synth(n_spk=12, per_spk=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_spk):
        y = (rng.random(per_spk) < 0.12).astype(int)
        prob = np.clip(0.05 + 0.25 * y + rng.normal(0, 0.12, per_spk), 0.001, 0.999)       # weak model signal
        mismatch = ((rng.random(per_spk) < 0.04) | ((y == 1) & (rng.random(per_spk) < 0.55))).astype(int)   # independent, informative channel
        gop = -1.0 - 1.2 * y - 0.6 * mismatch + rng.normal(0, 0.8, per_spk)
        rows.append(pd.DataFrame({"speaker": f"s{s:02d}", "y": y, "prob": prob, "mismatch": mismatch, "gop_mean": gop, "gop_max": gop + 0.3}))
    return pd.concat(rows, ignore_index=True)


def test_macro_f1_perfect_and_all_one_class():
    y = np.array([0, 0, 1, 1])
    assert E.macro_f1(y, y) == 1.0
    assert E.macro_f1(y, np.zeros(4, int)) == pytest.approx((2 * 0.5 * 1 / 1.5 + 0) / 2)


def test_auroc_matches_sklearn_and_handles_ties():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.normal(size=500) + y, 1)
    assert E.auroc(y, s) == pytest.approx(roc_auc_score(y, s))
    with pytest.raises(ValueError):
        E.auroc(np.zeros(5, int), np.arange(5))


def test_best_threshold_separable():
    y = np.array([0] * 90 + [1] * 10)
    s = np.concatenate([np.linspace(0, 0.4, 90), np.linspace(0.6, 1, 10)])
    t = E.best_threshold(y, s)
    assert 0.35 <= t < 0.6 and E.macro_f1(y, s > t) == pytest.approx(1.0)


def test_logit_clips():
    assert np.isfinite(E.logit([0.0, 1.0])).all()


def test_features_fill_with_training_median():
    d = pd.DataFrame({"prob": [0.1, 0.2, 0.3], "gop_mean": [-1.0, np.nan, -3.0], "mismatch": [0, 1, 0]})
    X, fill = E.features(d)
    assert fill == -2.0 and X[1, 1] == -2.0 and X.shape == (3, 3)
    X2, _ = E.features(d, gop_fill=-5.0)
    assert X2[1, 1] == -5.0


def test_fusion_fit_score_flag_and_missing_gop():
    d = _synth()
    fu = E.Fusion().fit(d)
    s = fu.score(d)
    assert s.shape == (len(d),) and ((s >= 0) & (s <= 1)).all()
    assert E.auroc(d["y"], s) > E.auroc(d["y"], d["prob"])
    d2 = d.copy(); d2.loc[:5, "gop_mean"] = np.nan
    assert np.isfinite(fu.score(d2)).all()
    assert fu.flag(d).dtype == bool


def test_loso_never_uses_the_held_out_speaker():
    d = _synth(n_spk=6, per_spk=150)
    L = E.loso_flags(d)
    # changing one speaker's labels must not change the decisions on that same speaker's rows through anything but its own features
    d2 = d.copy()
    d2.loc[d2.speaker == "s00", "y"] = 1 - d2.loc[d2.speaker == "s00", "y"]
    L2 = E.loso_flags(d2)
    assert np.array_equal(L["flags"]["fusion"][d.speaker == "s00"], L2["flags"]["fusion"][d.speaker == "s00"])
    assert np.array_equal(L["flags"]["mt"][d.speaker == "s00"], L2["flags"]["mt"][d.speaker == "s00"])


def test_loso_fusion_beats_single_system_when_the_channel_is_informative():
    d = _synth()
    L = E.loso_flags(d)
    y = d["y"].to_numpy()
    assert E.macro_f1(y, L["flags"]["fusion"]) > E.macro_f1(y, L["flags"]["mt"]) + 0.01


def _write_run(tmp, d, model="lv60"):
    pass


def test_select_and_test_end_to_end_with_a_single_test_run(tmp_path, monkeypatch):
    val, test = _synth(n_spk=10, seed=1), _synth(n_spk=14, seed=2)
    monkeypatch.setattr(E, "load_joined", lambda model, split, an=None, run=None: val if split == "val" else test)
    dec = E.cmd_select("lv60", out=tmp_path)
    assert dec["adopt_fusion"] is True and dec["fusion_gain_loso_macro_f1"] >= E.MARGIN
    assert (tmp_path / "us114_A_selection.csv").exists()
    json.loads((tmp_path / "us114_A_decision.json").read_text())
    df = E.cmd_test("lv60", out=tmp_path)
    assert list(df["system"]) == ["mt", "mismatch", "gop", "fusion", "gop_max"]
    assert df.loc[df.system == "fusion", "h6_delta_macro_f1"].iloc[0] > 0
    assert df.loc[df.system == "fusion", "macro_f1_lo"].iloc[0] <= df.loc[df.system == "fusion", "macro_f1"].iloc[0] <= df.loc[df.system == "fusion", "macro_f1_hi"].iloc[0]
    with pytest.raises(SystemExit):
        E.cmd_test("lv60", out=tmp_path)
