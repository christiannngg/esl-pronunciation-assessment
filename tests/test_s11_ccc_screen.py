"""Tests of the US 11.6 validation screen (numpy only)."""
from __future__ import annotations

import numpy as np
import pytest

from src.evaluation import s11_ccc_screen as C
from src.evaluation import s11_ctx_screen as S


def _w(root, tag, head, seed, val_score, rows, pred):
    d = root / tag / head / "fold0"
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"seed{seed}.npz", val_score=val_score, val_rows=rows, val_pred=pred)


def _world(root, wide: float, rmse_new: float, seeds=(0, 1)):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 11, 60).astype(float)
    y_all = {"word_accuracy": y, "phone_score": y.copy()}
    rows = np.arange(60)
    cands = {"v": ("ref", S.WP_HEADS)}
    for s in seeds:
        for h in S.WP_HEADS:
            _w(root, "ref", h, s, 1.0 if h != "phone_mispron_t1.0" else -0.7, rows, 5 + 0.3 * (y - 5))                  # compressed: slope 0.3
            _w(root, "s11_v", h, s, rmse_new if h != "phone_mispron_t1.0" else -0.7, rows, 5 + wide * (y - 5))
    return y_all, cands


def test_slope_is_the_cov_over_var_of_the_expert_score():
    y = np.array([0., 2, 4, 6]); assert C.slope(y, 0.5 * y + 1) == pytest.approx(0.5)


def test_eligible_when_both_slopes_rise_and_rmse_stays_within_3_percent(tmp_path):
    y_all, c = _world(tmp_path, 0.8, 1.02)
    df = C.screen(tmp_path, y_all, c)
    d = C.decide(df, c)
    assert d["variants"]["v"]["eligible"] and d["selected"] == "v" and d["test_run"]
    assert df[df["head"] == "word_accuracy"]["slope_gain"].iloc[0] == pytest.approx(0.5)


def test_rmse_more_than_3_percent_worse_or_a_small_slope_gain_blocks(tmp_path):
    y_all, c = _world(tmp_path, 0.8, 1.05)
    d = C.decide(C.screen(tmp_path, y_all, c), c)
    assert not d["variants"]["v"]["eligible"] and set(d["variants"]["v"]["heads_rmse_worse_than_3pct"]) == {"word_accuracy", "phone_score"} and d["selected"] is None
    y_all, c = _world(tmp_path / "b", 0.32, 1.0)                                                   # slope +0.02 < 0.05
    assert not C.decide(C.screen(tmp_path / "b", y_all, c), c)["variants"]["v"]["eligible"]


def test_missing_candidate_is_reported(tmp_path):
    d = C.decide(C.screen(tmp_path, {}, {}), {"v": ("ref", S.WP_HEADS)})
    assert d["variants"]["v"]["status"] == "missing" and d["selected"] is None
