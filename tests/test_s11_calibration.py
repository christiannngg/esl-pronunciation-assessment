"""US 11.3: calibration helpers, the adoption rule, and the select / test flow on synthetic bundles (numpy / pandas / scikit-learn only)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation import s11_calibration as C


def _data(n=600, compress=0.35, noise=0.4, seed=0, n_spk=12):
    rng = np.random.default_rng(seed)
    y = np.clip(np.round(rng.normal(8.0, 2.0, n)), 0, 10)
    pred = 8.0 + compress * (y - 8.0) + rng.normal(0, noise, n)
    spk = np.array([f"S{i % n_spk:02d}" for i in range(n)])
    return y, pred, spk


def test_basic_metrics():
    y = np.array([2.0, 4.0, 8.0, 10.0])
    assert C.rmse(y, y) == 0.0
    assert C.slope(y, 2 * y + 1) == pytest.approx(2.0)
    assert C.pcc(y, 3 * y - 5) == pytest.approx(1.0)
    assert C.low_bias(y, y + 1.0, 5.0) == pytest.approx(1.0)
    assert np.isnan(C.low_bias(np.array([6.0, 7.0]), np.array([6.0, 7.0]), 5.0))


def test_auroc_low_is_rank_based_and_map_invariant():
    y, p, _ = _data()
    a = C.auroc_low(y, p, 5.0)
    assert C.auroc_low(y, np.exp(p / 3), 5.0) == pytest.approx(a)       # any increasing map leaves it unchanged
    assert C.auroc_low(np.full(5, 9.0), np.arange(5.0), 5.0) != C.auroc_low(np.full(5, 9.0), np.arange(5.0), 5.0)  # no low rows -> nan
    assert C.auroc_low(np.array([1.0, 9.0]), np.array([1.0, 9.0]), 5.0) == 1.0


def test_varmatch_gives_truth_mean_and_sd():
    y, p, _ = _data()
    m = C.fit_varmatch(p, y)
    q = C.apply_map(m, p)
    assert q.mean() == pytest.approx(y.mean()) and q.std() == pytest.approx(y.std())


def test_isotonic_knots_reproduce_sklearn_and_are_monotone():
    from sklearn.isotonic import IsotonicRegression

    y, p, _ = _data()
    m = C.fit_isotonic(p, y)
    ref = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(p, y)
    grid = np.linspace(p.min() - 1, p.max() + 1, 200)
    assert np.allclose(C.apply_map(m, grid), ref.predict(grid))
    assert np.all(np.diff(C.apply_map(m, grid)) >= -1e-12)


def test_rule_thresholds():
    before = {"low_bias": 4.0, "rmse": 1.0}
    assert C.judge(before, {"low_bias": 2.8, "rmse": 1.05})["qualifies"]            # exactly 30 % and exactly +5 % still qualify
    assert not C.judge(before, {"low_bias": 2.9, "rmse": 1.0})["qualifies"]          # 27.5 % reduction
    assert not C.judge(before, {"low_bias": 1.0, "rmse": 1.06})["qualifies"]         # RMSE up 6 %
    assert not C.judge(before, {"low_bias": -4.0, "rmse": 1.0})["qualifies"]         # a bias that only flips sign is no reduction
    assert C.judge(before, {"low_bias": 5.0, "rmse": 1.0})["bias_reduction"] < 0


def test_choose_prefers_lower_validation_rmse_and_none():
    rows = [{"map": "isotonic", "qualifies": True, "val_rmse_after": 1.2}, {"map": "varmatch", "qualifies": True, "val_rmse_after": 1.1}]
    assert C.choose(rows) == "varmatch"
    rows[1]["qualifies"] = False
    assert C.choose(rows) == "isotonic"
    rows[0]["qualifies"] = False
    assert C.choose(rows) is None


def test_holm_matches_hand_values():
    assert np.allclose(C.holm([0.01, 0.04]), [0.02, 0.04])
    assert np.allclose(C.holm([0.03, 0.03]), [0.06, 0.06])


def test_loso_never_uses_the_held_out_speaker():
    y, p, spk = _data()
    base = C.loso_predictions("varmatch", p, y, spk)
    y2 = y.copy()
    y2[spk == "S03"] = 0.0                                                          # corrupt one speaker's truth
    other = C.loso_predictions("varmatch", p, y2, spk)
    assert np.allclose(base[spk == "S03"], other[spk == "S03"])                     # that speaker's own out-of-fold output is unchanged
    assert not np.allclose(base[spk != "S03"], other[spk != "S03"])                 # everyone else's fit did see the change


def _write_bundle(d, name, y, p, spk, val=False):
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / (f"MT-GN15__{name}__val.npz" if val else f"MT-GN15__{name}.npz"), y=y, pred=p, speaker=spk)


def test_select_and_test_flow_adopts_a_real_compression_fix(tmp_path):
    out, vd, td = tmp_path / "out", tmp_path / "val", tmp_path / "test"
    for head in C.HEADS:
        y, p, spk = _data(seed=1)
        _write_bundle(vd, head, y, p, spk, val=True)
        y, p, spk = _data(seed=2)
        _write_bundle(td, head, y, p, spk)
    sel = C.cmd_select(out, vd)
    assert set(sel["map"]) == {"isotonic", "varmatch"} and sel["adopted"].sum() <= len(C.HEADS)
    spec = json.loads((out / "us113_maps.json").read_text())
    assert spec["adopted"]["word_accuracy"] in C.MAPS                               # strongly compressed scores: some map meets the rule
    df = C.cmd_test(out, td)
    r = df[df["head"] == "word_accuracy"].iloc[0]
    assert r["after_rmse"] < r["before_rmse"] and r["after_slope"] > r["before_slope"] and r["family"] == "H5"
    assert 0.0 <= r["p_holm"] <= 1.0 and r["p_holm"] >= r["p_raw"]


def test_test_data_is_never_read_when_nothing_is_adopted(tmp_path):
    out, vd = tmp_path / "out", tmp_path / "val"
    for head in C.HEADS:
        y, p, spk = _data(compress=1.0, noise=0.0, seed=3)                          # perfectly calibrated: no bias to remove, nothing qualifies
        _write_bundle(vd, head, y, p, spk, val=True)
    C.cmd_select(out, vd)
    spec = json.loads((out / "us113_maps.json").read_text())
    assert all(v is None for v in spec["adopted"].values())
    df = C.cmd_test(out, tmp_path / "does_not_exist")                               # would raise if it tried to load test bundles
    assert (df["map"] == "none").all() and "not evaluated" in df["note"].iloc[0]
    assert isinstance(pd.read_csv(out / "us113_selection.csv"), pd.DataFrame)
