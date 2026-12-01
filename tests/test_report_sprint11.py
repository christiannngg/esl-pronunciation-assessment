"""US 11.9: Sprint 11 tables T8 / T9 and their registry entries (reads the committed results/tables/s11 files; the composite's own intervals are faked)."""
import pandas as pd
import pytest

from src.evaluation import report_external as EXT
from src.evaluation import report_sprint11 as S

S11_FILES = [S.S11 / "us115_test.csv", S.S11 / "us112_operating_points.csv", S.S11 / "us113_selection.csv", S.S11 / "us114_A_test.csv", S.S11 / "us116_decision.json"]
pytestmark = pytest.mark.skipif(not all(f.exists() for f in S11_FILES), reason="Sprint 11 result tables not present")


@pytest.fixture
def own(tmp_path):
    t = pd.read_csv(S.S11 / "us115_test.csv")
    rows = []
    for r in t.itertuples():
        rows.append({"system": "MT-GN15 (3-seed)", "head": r.head, "metric": r.metric, "value": r.ref, "lo": r.ref - 0.02, "hi": r.ref + 0.02, "n_boot": 500, "n_seeds": 3})
        rows.append({"system": S.COMPOSITE, "head": r.head, "metric": r.metric, "value": r.cand, "lo": r.cand - 0.02, "hi": r.cand + 0.02, "n_boot": 500, "n_seeds": 3})
    return pd.DataFrame(rows)


@pytest.fixture
def pub():
    return EXT.published_table()


def test_heads_table_has_the_three_heads_with_gopt_only_where_it_reports_them(own, pub):
    t = S.heads_table(pd.read_csv(S.S11 / "us115_test.csv"), own, pub)
    assert list(t["head"]) == ["word_accuracy", "phone_score", "phone_mispron_t1.0"]
    assert t.loc[t["head"] == "word_accuracy", "gopt"].iloc[0] == pytest.approx(0.533)
    assert t.loc[t["head"] == "phone_score", "gopt"].iloc[0] == pytest.approx(0.612)
    assert pd.isna(t.loc[t["head"] == "phone_mispron_t1.0", "gopt"].iloc[0])
    assert (t["cand_lo"] < t["cand"]).all() and (t["cand"] < t["cand_hi"]).all()


def test_the_gopt_verdict_follows_the_t7_rule(own, pub):
    t = S.heads_table(pd.read_csv(S.S11 / "us115_test.csv"), own, pub)
    w = t[t["head"] == "word_accuracy"].iloc[0]
    assert w.verdict_vs_gopt == EXT.verdict(w.cand_lo, w.cand_hi, 0.533, True)


def test_own_intervals_from_other_predictions_are_refused(own, pub):
    own.loc[(own["head"] == "word_accuracy") & (own.system == S.COMPOSITE), "value"] += 0.01
    with pytest.raises(ValueError, match="same predictions"):
        S.heads_table(pd.read_csv(S.S11 / "us115_test.csv"), own, pub)


def test_decisions_record_negative_results_and_what_is_served():
    d = S.decisions_table().set_index("id")
    assert not d.loc["us113_word_map", "adopted"] and not d.loc["us116_ccc", "adopted"]
    assert d.loc["us112_phone_flag", "served"] and d.loc["us112_word_practice", "served"]
    assert d.loc["us115_composite_word", "adopted"] and not d.loc["us115_composite_word", "served"]      # adopted by rule, not served (decision of Dec 1)
    assert not d.loc["us114_fusion", "served"]


def test_registry_keys_are_unique_and_cover_every_table_cell_used(own, pub):
    heads = S.heads_table(pd.read_csv(S.S11 / "us115_test.csv"), own, pub)
    reg = S.build_registry(heads, S.decisions_table())
    keys = [r["key"] for r in reg]
    assert len(keys) == len(set(keys)) == 62                      # audit_numbers expects exactly this many "s11." entries
    assert all(k.startswith("s11.") for k in keys)
