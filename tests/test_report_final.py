"""US 10.1a tests: pure helpers with hand-computed numbers, and the number registry against the real tables (skipped where results/final or the bundles are absent)."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation import report_final as RF
from src.evaluation import report_us71_pairs as RP

NUMBERS = RF.FINAL / "numbers.json"


def test_holm_matches_a_hand_computed_example_and_keeps_input_order():
    # sorted p: 0.01 (x3 = 0.03), 0.03 (x2 = 0.06), 0.04 (x1 = 0.04 -> raised to the running max 0.06)
    assert np.allclose(RF.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_holm_caps_at_one_and_never_lowers_a_p_value():
    p = np.array([0.5, 0.9, 0.002, 0.2])
    adj = RF.holm(p)
    assert (adj <= 1.0).all() and (adj >= p).all()


def test_improvement_sign_is_positive_when_the_second_system_is_better():
    assert RF.improvement("sent_accuracy", -0.1, 1.0) == pytest.approx(10.0)          # RMSE fell by 10%
    assert RF.improvement("phone_mispron_t1.0", 0.05, 0.5) == pytest.approx(10.0)     # macro-F1 rose by 10%
    assert RF.improvement("sent_accuracy", 0.1, 1.0) == pytest.approx(-10.0)


def test_significant_means_the_interval_excludes_zero():
    assert RF.significant(0.01, 0.2) and RF.significant(-0.3, -0.01)
    assert not RF.significant(-0.1, 0.1)


@pytest.mark.skipif(not NUMBERS.exists(), reason="run python -m src.evaluation.report_final first")
def test_every_registry_number_resolves_to_its_source():
    reg = json.loads(NUMBERS.read_text())["numbers"]
    assert len(reg) > 0
    assert len({e["key"] for e in reg}) == len(reg)                                    # keys are unique
    assert RF.check_registry(reg) == []


@pytest.mark.skipif(not NUMBERS.exists(), reason="run python -m src.evaluation.report_final first")
def test_registry_check_catches_a_changed_number_and_a_missing_row():
    reg = json.loads(NUMBERS.read_text())["numbers"]
    bad = copy.deepcopy(reg)
    bad[0]["value"] = bad[0]["value"] + 0.5
    bad[1]["where"] = {"task": "no_such_task"}
    assert len(RF.check_registry(bad)) == 2


@pytest.mark.skipif(not NUMBERS.exists() or RP.load_bundle("MT-GN15", "sent_accuracy") is None, reason="needs results/final and the MT-GN15 bundle")
def test_a_ladder_interval_recomputes_from_the_bundle():
    n_boot, seed = RF._bootstrap_cfg()
    table = pd.read_csv(RF.FINAL / "tables" / "t1_ladder.csv")
    row = table[(table.task == "sent_accuracy") & (table.system == "MT-GN15")].iloc[0]
    fresh = RF.ladder_table(n_boot, seed)
    r = fresh[(fresh.task == "sent_accuracy") & (fresh.system == "MT-GN15")].iloc[0]
    assert (r.lo, r.hi) == pytest.approx((row.lo, row.hi))


@pytest.mark.skipif(not NUMBERS.exists(), reason="run python -m src.evaluation.report_final first")
def test_headline_families_have_the_declared_sizes_and_holm_never_lowers_p():
    head = pd.read_csv(RF.FINAL / "tables" / "t2_headline.csv")
    assert (head.family == "H1").sum() == 9 and (head.family == "H2").sum() == 7
    assert (head.p_holm >= head.p_floored - 1e-12).all()


# ---- part 2: extra tables, prose evidence ----
def test_extra_tables_shapes():
    from src.evaluation import report_final_extra as EX
    assert len(EX.multitask_table()) == 14                      # 2 candidates x 7 SO762 heads
    assert set(EX.age_gap_table().system) == {"FT-base", "MT-GN15"}
    assert len(EX.ablation_table()) == 21                       # 3 causes x 7 heads
    assert len(EX.weakness_table()) == 5


def test_extra_intervals_ordered():
    from src.evaluation import report_final_extra as EX
    m = EX.multitask_table()
    assert (m.improvement_lo_pct <= m.improvement_hi_pct).all()
    g = EX.age_gap_table()
    assert (g.gap_lo_pct <= g.gap_hi_pct).all()


def test_extra_registry_resolves_and_prose_tamper_detected():
    import copy
    from src.evaluation import report_final_extra as EX
    reg = EX.build_registry()
    assert RF.check_registry(reg, RF.REPO) == []
    bad = copy.deepcopy(reg)
    for e in bad:
        if e["key"] == "serving.latency.alignment_share_pct":
            e["evidence"] = "Alignment is about 50 % of the time"
    assert RF.check_registry(bad, RF.REPO) != []
