"""Tests of the US 11.5 validation screen (numpy only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation import s11_ctx_screen as S


def _write(root, tag, head, seed, val_score, rows=None, pred=None):
    d = root / tag / head / "fold0"
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"seed{seed}.npz", val_score=val_score, val_rows=np.arange(5) if rows is None else rows, val_pred=np.zeros(5) if pred is None else pred)


def _world(root, ref_err, var_err, var_pred_word, var_pred_phone, seeds=(0, 1)):
    y = {"word_accuracy": np.array([0., 1, 2, 3, 4]), "phone_score": np.array([4., 3, 2, 1, 0])}
    for s in seeds:
        for h in S.HEADS:
            clf = h == "phone_mispron_t1.0"
            ref_v = -(1 - ref_err[h]) if clf else ref_err[h]
            var_v = -(1 - var_err[h]) if clf else var_err[h]
            pr = {"word_accuracy": y["word_accuracy"] + np.array([.5, -.5, .5, -.5, .5]) * 3, "phone_score": y["phone_score"] + np.array([.5, -.5, .5, -.5, .5]) * 3}
            _write(root, S.REF_TAG, h, s, ref_v, pred=pr.get(h))
            _write(root, "s11_ctx", h, s, var_v, pred={"word_accuracy": var_pred_word, "phone_score": var_pred_phone}.get(h))
    return y


BASE = {h: 0.8 for h in S.HEADS} | {"phone_mispron_t1.0": 0.35}


def test_error_of_and_pcc():
    assert S.error_of("word_accuracy", 0.75) == 0.75 and S.error_of("phone_mispron_t1.0", -0.65) == pytest.approx(0.35)
    assert S.pcc([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)


def test_eligible_when_a_target_gains_and_no_head_is_worse(tmp_path):
    y = _world(tmp_path, BASE, BASE, np.array([0., 1, 2, 3, 4]), np.array([4., 3, 2, 1, 0]))        # variant predicts perfectly: PCC 1.0 vs the noisy reference
    per, summ = S.screen(tmp_path, S.REF_TAG, ["ctx"], y)
    d = S.decide(summ, ["ctx"])
    assert d["variants"]["ctx"]["eligible"] and d["selected"] == "ctx" and d["test_run"] and d["variants"]["ctx"]["n_seeds"] == 2
    assert len(per) == 2 * len(S.HEADS)


def test_a_head_more_than_2_percent_worse_blocks_the_variant(tmp_path):
    var = dict(BASE, sent_total=0.8 * 1.03)                                                       # +3 % RMSE on a sentence head
    y = _world(tmp_path, BASE, var, np.array([0., 1, 2, 3, 4]), np.array([4., 3, 2, 1, 0]))
    _, summ = S.screen(tmp_path, S.REF_TAG, ["ctx"], y)
    d = S.decide(summ, ["ctx"])
    assert not d["variants"]["ctx"]["eligible"] and "sent_total" in d["variants"]["ctx"]["heads_worse_than_2pct"] and d["selected"] is None and not d["test_run"]
    var = dict(BASE, sent_total=0.8 * 1.015)                                                      # +1.5 % is inside the tolerance
    _world(tmp_path, BASE, var, np.array([0., 1, 2, 3, 4]), np.array([4., 3, 2, 1, 0]))
    assert S.decide(S.screen(tmp_path, S.REF_TAG, ["ctx"], y)[1], ["ctx"])["variants"]["ctx"]["eligible"]


def test_a_classifier_that_loses_more_than_2_percent_f1_error_blocks_the_variant(tmp_path):
    var = dict(BASE, **{"phone_mispron_t1.0": 0.35 * 1.05})
    y = _world(tmp_path, BASE, var, np.array([0., 1, 2, 3, 4]), np.array([4., 3, 2, 1, 0]))
    assert not S.decide(S.screen(tmp_path, S.REF_TAG, ["ctx"], y)[1], ["ctx"])["variants"]["ctx"]["eligible"]


def test_no_gain_means_not_eligible_and_no_test_run(tmp_path):
    y = _world(tmp_path, BASE, BASE, None, None)
    # reference and variant predict identically on the targets -> gain 0
    for h in S.TARGETS:
        ref = np.load(tmp_path / S.REF_TAG / h / "fold0" / "seed0.npz")
        for s in (0, 1):
            _write(tmp_path, "s11_ctx", h, s, float(ref["val_score"]), pred=ref["val_pred"])
    d = S.decide(S.screen(tmp_path, S.REF_TAG, ["ctx"], y)[1], ["ctx"])
    assert not d["variants"]["ctx"]["eligible"] and d["selected"] is None


def test_only_seeds_present_for_both_are_compared(tmp_path):
    y = _world(tmp_path, BASE, BASE, np.array([0., 1, 2, 3, 4]), np.array([4., 3, 2, 1, 0]), seeds=(0,))
    _write(tmp_path, S.REF_TAG, "sent_total", 1, 0.8)                                              # seed 1 exists for ONE head of the reference only
    assert S.seeds_of(tmp_path, S.REF_TAG) == {0}
    assert S.decide(S.screen(tmp_path, S.REF_TAG, ["ctx"], y)[1], ["ctx"])["variants"]["ctx"]["n_seeds"] == 1


def test_missing_variant_is_reported_not_crashing(tmp_path):
    y = _world(tmp_path, BASE, BASE, np.array([0., 1, 2, 3, 4]), np.array([4., 3, 2, 1, 0]))
    d = S.decide(S.screen(tmp_path, S.REF_TAG, ["ctx", "ctxgop"], y)[1], ["ctx", "ctxgop"])
    assert d["variants"]["ctxgop"]["status"] == "missing" and d["selected"] == "ctx"


def test_two_eligible_variants_pick_the_larger_summed_gain(tmp_path):
    y = _world(tmp_path, BASE, BASE, np.array([0., 1, 2, 3, 4]), np.array([4., 3, 2, 1, 0]))
    for h in S.HEADS:
        for s in (0, 1):
            ref = np.load(tmp_path / "s11_ctx" / h / "fold0" / f"seed{s}.npz")
            noisy = np.asarray(ref["val_pred"]) + (np.array([.2, -.2, .2, -.2, .2]) if h in S.TARGETS else 0)
            _write(tmp_path, "s11_ctxgop", h, s, float(ref["val_score"]), pred=noisy)
    d = S.decide(S.screen(tmp_path, S.REF_TAG, ["ctx", "ctxgop"], y)[1], ["ctx", "ctxgop"])
    assert d["variants"]["ctx"]["eligible"] and d["variants"]["ctxgop"]["eligible"] and d["selected"] == "ctx"


def test_wp_mode_screens_only_the_three_word_phone_heads(tmp_path):
    y = _world(tmp_path, BASE, BASE, np.array([0., 1, 2, 3, 4]), np.array([4., 3, 2, 1, 0]))
    import shutil
    for h in S.HEADS:                                                                 # a variant that only has the word / phone heads
        if h not in S.WP_HEADS:
            shutil.rmtree(tmp_path / "s11_ctx" / h)
    assert S.seeds_of(tmp_path, "s11_ctx") == set() and S.seeds_of(tmp_path, "s11_ctx", S.WP_HEADS) == {0, 1}
    _, summ = S.screen(tmp_path, S.REF_TAG, ["ctx"], y, S.WP_HEADS)
    assert set(summ["head"]) == set(S.WP_HEADS) and S.decide(summ, ["ctx"])["selected"] == "ctx"
