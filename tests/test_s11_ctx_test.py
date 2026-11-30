"""Tests of the US 11.5 test evaluation (numpy; the bootstrap itself is the project's tested one)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation import s11_ctx_test as T
from src.models.baselines import build_tasks, load_config as load_baseline_config


def test_adjust_counts_untested_heads_of_the_family_as_p_one():
    adj = T.adjust([0.001, 0.2, 0.5])
    np.testing.assert_allclose(adj, [min(0.001 * 7, 1), min(max(0.2 * 6, 0.007), 1), min(max(0.5 * 5, 1.2), 1)])
    assert (adj >= np.array([0.001, 0.2, 0.5])).all() and (adj <= 1).all()
    assert T.adjust([0.01], family=1)[0] == pytest.approx(0.01)


def test_reading_needs_interval_and_holm():
    assert T.reading(0.05, 0.02, 0.08, 0.01) == "better"
    assert T.reading(-0.05, -0.08, -0.02, 0.01) == "worse"
    assert T.reading(0.05, 0.02, 0.08, 0.2) == "no significant change"            # interval excludes 0 but Holm does not
    assert T.reading(0.05, -0.01, 0.08, 0.01) == "no significant change"


def test_pair_primary_reports_pcc_and_rmse_on_the_same_rows():
    rng = np.random.default_rng(0)
    n = 300
    y = rng.integers(0, 11, n).astype(float)
    meta = pd.DataFrame({"speaker": np.repeat([f"s{i}" for i in range(30)], 10)})
    ref = {"y": y, "pred": y + rng.normal(0, 3, n), "meta": meta}
    cand = {"y": y, "pred": y + rng.normal(0, 1, n), "meta": meta}
    task = build_tasks(load_baseline_config())["word_accuracy"]
    r = T.pair_primary(task, ref, cand, 200, 0)
    assert r["metric"] == "pcc" and r["cand"] > r["ref"] and r["delta"] > 0 and r["lo"] > 0 and r["rmse_delta"] < 0 and r["rmse_hi"] < 0
    with pytest.raises(AssertionError):
        T.pair_primary(task, ref, {**cand, "y": y[::-1].copy()}, 50, 0)


def test_run_refuses_a_second_test_look(tmp_path):
    (tmp_path / "us115_test.csv").write_text("x\n")
    with pytest.raises(SystemExit, match="once per system"):
        T.run("ctxgop_wp", tmp_path)
