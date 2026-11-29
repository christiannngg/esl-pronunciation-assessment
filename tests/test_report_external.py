"""US 11.1 tests: the verdict rule with hand-computed cases, the published-values file, the same-test-set check, and agreement between the tables, the
registry and a fresh build (skipped where results/final or the prediction bundles are absent)."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation import report_external as EX
from src.evaluation import report_final as RF
from src.evaluation import report_us71_pairs as RP

FINAL_T = RF.FINAL / "tables"
HAVE_FINAL = (FINAL_T / "t7_external.csv").exists() and (FINAL_T / "t1_ladder.csv").exists()


def test_verdict_when_higher_is_better():
    assert EX.verdict(0.60, 0.70, 0.65, True) == "not_distinguishable"
    assert EX.verdict(0.60, 0.70, 0.60, True) == "not_distinguishable"      # an interval end counts as inside
    assert EX.verdict(0.60, 0.70, 0.75, True) == "ref_better"               # the published value is above our whole interval
    assert EX.verdict(0.60, 0.70, 0.55, True) == "ours_better"


def test_verdict_when_lower_is_better():
    assert EX.verdict(0.06, 0.12, 0.05, False) == "ref_better"              # published error below our whole interval
    assert EX.verdict(0.06, 0.12, 0.15, False) == "ours_better"
    assert EX.verdict(0.06, 0.12, 0.09, False) == "not_distinguishable"


def test_published_file_has_provenance_and_only_the_comparable_rows():
    pub = EX.published_table()
    assert set(pub.acoustic_model) == {"Librispeech"}                       # the proprietary-acoustic-model rows are not comparable (the paper says so)
    assert pub.verified_on.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    assert (pub.n_runs == 5).all()
    assert set(EX.TASKS) <= set(pub[pub.metric == "pcc"].compared_to.dropna())
    assert pub[pub.metric == "pcc"]["mean"].between(-1, 1).all()


def test_published_file_rejects_a_row_without_provenance(tmp_path):
    df = pd.read_csv(EX.PUBLISHED)
    df.loc[0, "table"] = np.nan
    bad = tmp_path / "g.csv"
    df.to_csv(bad, index=False)
    with pytest.raises(ValueError, match="needs paper, table"):
        EX.published_table(bad)


def test_published_file_rejects_a_duplicate_comparison(tmp_path):
    df = pd.read_csv(EX.PUBLISHED)
    df = pd.concat([df, df[(df.compared_to == "sent_total") & (df.metric == "pcc")]])
    bad = tmp_path / "g.csv"
    df.to_csv(bad, index=False)
    with pytest.raises(ValueError, match="two rows"):
        EX.published_table(bad)


@pytest.fixture(scope="module")
def built():
    if not HAVE_FINAL:
        pytest.skip("run python -m src.evaluation.report_final first")
    pub = EX.published_table()
    ours = EX.our_pcc_table(check_bundles=False)
    ladder = pd.read_csv(FINAL_T / "t1_ladder.csv")
    return pub, ours, ladder, EX.external_table(ours, pub), EX.compare_table(ours, pub, ladder)


def test_we_score_exactly_the_published_test_items(built):
    cmp = built[4]
    assert cmp.same_test_set.all()
    assert set(cmp.n_items_paper) == {2500, 15967, 47369}                   # utterances, words, phones of the official test split


def test_difference_and_verdict_follow_the_rule(built):
    cmp = built[4]
    assert np.allclose(cmp["diff"], cmp.ours - cmp.gopt)
    for r in cmp.itertuples():
        assert r.verdict == EX.verdict(r.ours_lo, r.ours_hi, r.gopt, r.better == "higher")
        assert r.gopt_in_interval == (r.verdict == "not_distinguishable")


def test_phone_mse_row_is_the_squared_rmse(built):
    cmp, ladder = built[4], built[2]
    row = cmp[cmp.task == "phone_score_mse"].iloc[0]
    rmse = ladder[(ladder.task == "phone_score") & (ladder.system == EX.OURS)].iloc[0]
    assert row.ours == pytest.approx(rmse.test ** 2)
    assert row.ours_lo == pytest.approx(rmse.lo ** 2) and row.ours_hi == pytest.approx(rmse.hi ** 2)
    assert row.better == "lower"


def test_external_table_has_every_system_for_every_task_and_the_published_interval(built):
    ext = built[3]
    assert len(ext) == len(EX.TASKS) * (len(EX.SYSTEMS) + 1)
    g = ext[ext.system == EX.GOPT]
    assert len(g) == len(EX.TASKS)
    assert np.allclose(g.hi - g.value, g.value - g.lo)                      # mean +/- 1 SD is symmetric


def test_registry_entries_resolve_to_the_saved_tables(built):
    if not HAVE_FINAL:
        pytest.skip("needs results/final")
    reg = EX.build_registry(built[3], built[4])
    assert len(reg) == 132 and len({e["key"] for e in reg}) == len(reg)
    assert RF.check_registry(reg) == []


def test_saved_tables_equal_a_fresh_build(built):
    _, _, _, ext, cmp = built
    pd.testing.assert_frame_equal(ext, pd.read_csv(FINAL_T / "t7_external.csv"), check_dtype=False, atol=1e-9)
    pd.testing.assert_frame_equal(cmp, pd.read_csv(FINAL_T / "t7_external_compare.csv"), check_dtype=False, atol=1e-9)


@pytest.mark.skipif(RP.load_bundle("MT-GN15", "word_accuracy") is None, reason="needs the prediction bundles in results/analysis/us71")
def test_our_pcc_recomputes_from_the_prediction_bundles():
    assert len(EX.our_pcc_table(check_bundles=True)) == len(EX.TASKS) * len(EX.SYSTEMS)
