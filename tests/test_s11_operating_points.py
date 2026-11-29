import numpy as np
import pytest

from src.evaluation import s11_operating_points as op


def test_counts_and_prf():
    truth = [1, 1, 1, 0, 0, 0]
    flag = [1, 1, 0, 1, 0, 0]
    c = op.counts(truth, flag)
    assert (c["tp"], c["fp"], c["fn"], c["n"], c["flagged"]) == (2, 1, 1, 6, 3)
    r = op.prf(c)
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["f2"] == pytest.approx(2 / 3)
    assert r["false_alarms_per_100"] == pytest.approx(100 / 6)


def test_prf_no_flags_is_zero_not_error():
    r = op.prf(op.counts([1, 0], [0, 0]))
    assert r["precision"] == 0 and r["recall"] == 0 and r["f2"] == 0


def test_f2_weights_recall_over_precision():
    # same F1-ish trade: high recall low precision beats the reverse under beta=2
    truth = np.array([1] * 10 + [0] * 90)
    high_recall = np.array([1] * 10 + [1] * 30 + [0] * 60)
    high_precision = np.array([1] * 3 + [0] * 7 + [0] * 90)
    assert op.f2_of(truth, high_recall) > op.f2_of(truth, high_precision)


def test_phone_flag_is_strictly_above_threshold():
    prob = np.array([0.1, 0.2, 0.3])
    df = op.scan_phone(prob, [0, 1, 1], grid=np.array([0.2]))
    assert int(df.loc[0, "flagged"]) == 1  # 0.2 itself is not flagged


def test_pick_max_f2_tie_breaks():
    import pandas as pd
    df = pd.DataFrame({"t": [0.1, 0.2, 0.3], "f2": [0.5, 0.5, 0.4]})
    assert op.pick_max_f2(df, "t", larger_wins=True) == 0.2
    assert op.pick_max_f2(df, "t", larger_wins=False) == 0.1


def test_scan_word_flags_below_cut():
    pred = np.array([4.0, 6.0, 9.0])
    expert = np.array([3.0, 6.5, 9.0])  # low = < 7
    df = op.scan_word(pred, expert, grid=np.array([5.0]))
    assert int(df.loc[0, "tp"]) == 1 and int(df.loc[0, "fp"]) == 0 and int(df.loc[0, "fn"]) == 1


def test_pick_clear_finds_smallest_qualifying_value():
    rng = np.random.default_rng(0)
    pred = np.linspace(3, 10, 2000)
    expert = np.where(pred > 8, 9.0, 5.0) + rng.normal(0, 0.01, pred.size)
    c = op.pick_clear(pred, expert, c1=5.0, share=0.95, min_n=100)
    assert 7.5 <= c <= 8.5
    assert c > 5.0


def test_pick_clear_falls_back_when_never_clear():
    pred = np.linspace(3, 10, 500)
    expert = np.full(500, 2.0)
    assert op.pick_clear(pred, expert, c1=5.0) == op.CURRENT["clear_from"]


def test_pick_clear_needs_enough_words():
    pred = np.linspace(3, 10, 500)
    expert = np.full(500, 9.0)
    # no value leaves >= 100 words above c when min_n is larger than the data
    assert op.pick_clear(pred, expert, c1=5.0, min_n=10_000) == op.CURRENT["clear_from"]


def test_pick_clear_never_returns_at_or_below_c1():
    pred = np.linspace(3, 10, 1000)
    expert = np.full(1000, 9.0)
    assert op.pick_clear(pred, expert, c1=6.0, min_n=100) > 6.0


def test_clear_stats_empty_is_nan():
    s = op.clear_stats(np.array([1.0, 2.0]), np.array([9.0, 9.0]), 5.0)
    assert s["clear_words"] == 0 and np.isnan(s["clear_expert_ge8_pct"])


def test_holm_matches_hand_values():
    adj = op.holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    assert np.all(adj <= 1.0)


def test_holm_is_monotone_in_raw_order():
    p = np.array([0.001, 0.2, 0.01, 0.5])
    adj = op.holm(p)
    order = np.argsort(p)
    assert np.all(np.diff(adj[order]) >= -1e-12)


def test_test_split_is_evaluated_once(tmp_path):
    (tmp_path / "us112_operating_points.csv").write_text("x\n")
    with pytest.raises(SystemExit):
        op.cmd_test(tmp_path, tmp_path)
