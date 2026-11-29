"""
US 10.1a, part 2 of report_final: multi-task, generalization, weakness-fix and serving tables, the figures F3-F7 and the matching registry entries.

Everything here only READS saved sprint tables (and two Sprint 9 documents for numbers that exist only in prose). `build_all` is called by
src.evaluation.report_final.main; it returns registry entries in the same format as report_final.build_registry.

Units: tasks mix RMSE (0-10 scales, different ranges) and macro-F1, so figures that put several tasks on one axis use a unit-free percentage:
    improvement % = 100 * (change in the metric, signed so that positive = better) / (the first system's metric)
    gap %         = 100 * (child/teen minus adult error, or adult minus child/teen F1) / (adult value)      positive = child/teen worse
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import report_us71 as R71
from src.evaluation import report_final as RF

REPO = RF.REPO
T = RF.TABLES
SO762 = R71.SO762
MAIN_CAUSES = ["representation", "fine-tuning", "sharing (GradNorm)"]


# --------------------------------------------------------------------------- #
# registry helpers
# --------------------------------------------------------------------------- #
def raw_entry(key: str, source: str, where: dict, column: str, precision: int = 3) -> dict:
    """A registry entry whose value is read from the source itself (so it cannot be mistyped); exactly one row must match."""
    df = pd.read_csv(REPO / source)
    mask = np.ones(len(df), bool)
    for k, v in where.items():
        mask &= (df[k] == v).to_numpy()
    if mask.sum() != 1:
        raise ValueError(f"{key}: {mask.sum()} rows match {where} in {source}")
    return {"key": key, "value": round(float(df.loc[mask, column].iloc[0]), precision), "source": source, "where": where, "column": column,
            "precision": precision}


def prose_entry(key: str, value: float, source: str, evidence: str, precision: int = 3) -> dict:
    return {"key": key, "value": value, "source": source, "evidence": evidence, "precision": precision, "kind": "prose (not recomputed)"}


def _rel(adj: float, base: float) -> float:
    return 100.0 * adj / base


# --------------------------------------------------------------------------- #
# T3: single-task vs multi-task per head (MT-full and MT-GN15), and the transfer diagnosis
# --------------------------------------------------------------------------- #
def multitask_table() -> pd.DataFrame:
    h = pd.read_csv(T / "multitask" / "us63_heads.csv")
    h = h[h.candidate.isin(["full", "gradnorm_a15"])].copy()
    rows = []
    for r in h.itertuples():
        a, b = RF.improvement(r.task, r.d_vs_st_lo, r.st_test), RF.improvement(r.task, r.d_vs_st_hi, r.st_test)
        rows.append({"task": r.task, "candidate": {"full": "MT-full", "gradnorm_a15": "MT-GN15"}[r.candidate], "metric": r.metric,
                     "st_test": r.st_test, "mt_test": r.cand_test, "delta": r.d_vs_st, "lo": r.d_vs_st_lo, "hi": r.d_vs_st_hi, "p": r.d_vs_st_p,
                     "verdict_vs_st": r.verdict_vs_st, "improvement_pct": RF.improvement(r.task, r.d_vs_st, r.st_test),
                     "improvement_lo_pct": min(a, b), "improvement_hi_pct": max(a, b)})
    order = {t: i for i, t in enumerate(SO762)}
    return pd.DataFrame(rows).sort_values(["candidate", "task"], key=lambda s: s.map(order) if s.name == "task" else s).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# T4: child/teen vs adult gap, and what changes it
# --------------------------------------------------------------------------- #
def age_gap_table() -> pd.DataFrame:
    g = pd.read_csv(T / "generalization" / "us81_age_gap.csv")
    g = g[g.system.isin(["FT-base", "MT-GN15"]) & g.task.isin(SO762)].copy()
    g["gap_pct"] = [_rel(x, a) for x, a in zip(g.adverse_gap, g.adult_value)]
    g["gap_lo_pct"] = [_rel(x, a) for x, a in zip(g.lo, g.adult_value)]
    g["gap_hi_pct"] = [_rel(x, a) for x, a in zip(g.hi, g.adult_value)]
    cols = ["task", "system", "metric", "child_value", "adult_value", "adverse_gap", "lo", "hi", "p_raw", "family", "p_holm", "reading",
            "gap_pct", "gap_lo_pct", "gap_hi_pct"]
    return g[cols].reset_index(drop=True)


def ablation_table() -> pd.DataFrame:
    ab = pd.read_csv(T / "generalization" / "us82_ablation.csv")
    gap = pd.read_csv(T / "generalization" / "us81_age_gap.csv")
    ab = ab[ab.cause.isin(MAIN_CAUSES) & ab.task.isin(SO762)].copy()
    adult = {(r.task, r.system): r.adult_value for r in gap.itertuples()}
    base = [adult[(t, c.split(" -> ")[0])] for t, c in zip(ab.task, ab.contrast)]
    for col, name in (("delta_gap", "delta_gap_pct"), ("gap_lo", "gap_lo_pct"), ("gap_hi", "gap_hi_pct")):
        ab[name] = [_rel(x, b) for x, b in zip(ab[col], base)]
    return ab[["task", "contrast", "cause", "metric", "delta_gap", "gap_lo", "gap_hi", "p_raw", "family", "p_holm", "delta_gap_pct", "gap_lo_pct", "gap_hi_pct"]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# T5: weakness-to-fix ledger (numbers only; the text is docs/weakness_fix_casebook.md)
# --------------------------------------------------------------------------- #
def weakness_table() -> pd.DataFrame:
    a = pd.read_csv(T / "baseline" / "us33_before_after.csv")
    a = a[(a.task == "phone_mispron_t1.0") & (a.model == "logreg") & (a.fix == "cw+thr")].iloc[0]      # the validation-chosen baseline of the ladder (B)
    b = pd.read_csv(T / "finetune" / "us53_headline.csv").set_index("task").loc["sent_accuracy"]
    tr = pd.read_csv(T / "multitask" / "us62_transfer.csv").set_index("task").loc["phone_mispron_t1.0"]
    hd = pd.read_csv(T / "multitask" / "us63_heads.csv")
    gn = hd[(hd.candidate == "gradnorm_a15") & (hd.task == "phone_mispron_t1.0")].iloc[0]
    d = pd.read_csv(T / "fix" / "us83_final_test.csv").set_index("task").loc["phone_mispron_t1.0"]
    rows = [
        dict(case="class imbalance (US 3.3)", sprint=3, task="phone_mispron_t1.0", metric="macro_f1", better="higher", before=a.before_macro_f1, after=a.after_macro_f1,
             delta=a.delta_macro_f1, lo=a.delta_macro_f1_lo, hi=a.delta_macro_f1_hi, p=a.delta_macro_f1_p, outcome="fixed for detection (class weights + threshold)"),
        dict(case="over-fitting fix, selected variant (US 5.3)", sprint=5, task="sent_accuracy", metric="rmse", better="lower", before=b.test_before, after=b.test_after,
             delta=b.d_vs_base, lo=b.d_vs_base_lo, hi=b.d_vs_base_hi, p=np.nan, outcome="stability improved; test RMSE did not improve"),
        dict(case="negative transfer, equal weights (US 6.2)", sprint=6, task="phone_mispron_t1.0", metric="macro_f1", better="higher", before=tr.st, after=tr.mt,
             delta=tr.delta, lo=tr.lo, hi=tr.hi, p=tr.p, outcome="negative transfer on the starved head"),
        dict(case="GradNorm alpha 1.5 (US 6.3)", sprint=6, task="phone_mispron_t1.0", metric="macro_f1", better="higher", before=gn.st_test, after=gn.cand_test,
             delta=gn.d_vs_st, lo=gn.d_vs_st_lo, hi=gn.d_vs_st_hi, p=gn.d_vs_st_p, outcome="parity with single-task restored (not a rule-adopted fix)"),
        dict(case="child/teen gap fix (US 8.3)", sprint=8, task="phone_mispron_t1.0", metric="adverse gap (macro-F1)", better="lower", before=d.gap_control, after=d.gap_fix,
             delta=d.gap_delta, lo=d.gap_lo, hi=d.gap_hi, p=d.gap_p, outcome="negative result: gap did not narrow"),
    ]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# T6: serving
# --------------------------------------------------------------------------- #
def align_summary() -> pd.DataFrame:
    a = pd.read_csv(T / "serving" / "align_sensitivity.csv")
    stats = {
        "n_clips": len(a),
        "clips_with_changed_flags": int((a.flags_changed > 0).sum()),
        "max_flags_changed_in_one_clip": int(a.flags_changed.max()),
        "max_abs_change_sentence_total": float(a.d_sent_total.abs().max()),
        "median_max_boundary_ms": float(a.max_boundary_ms.median()),
        "max_boundary_ms": float(a.max_boundary_ms.max()),
        "mean_abs_change_word_accuracy": float(a.d_word_mean.mean()),
    }
    return pd.DataFrame({"statistic": list(stats), "value": list(stats.values())})


DOC = "docs/us91_iter1_results.md"
PROSE = [
    ("serving.latency.model_forward_median_s", 0.09, DOC, "median 0.09 s, p90 0.11 s"),
    ("serving.latency.model_forward_p90_s", 0.11, DOC, "median 0.09 s, p90 0.11 s"),
    ("serving.latency.align_one_low_s", 3.4, DOC, "3.4-3.7 s warm"),
    ("serving.latency.align_one_high_s", 3.7, DOC, "3.4-3.7 s warm"),
    ("serving.latency.alignment_share_pct", 97, DOC, "Alignment is about 97 % of the time"),
    ("serving.align.phones_over_100ms", 41, DOC, "41 of 500 phones differ by more than 100 ms, in 12 clips"),
    ("serving.align.phones_total", 500, DOC, "41 of 500 phones differ by more than 100 ms, in 12 clips"),
    ("serving.align.clips_with_phones_over_100ms", 12, DOC, "41 of 500 phones differ by more than 100 ms, in 12 clips"),
    ("serving.latency.end_to_end_s", 4, "docs/us91_backend.md", "Latency is about 4 s, mostly MFA."),
]


# numbers of the weakness casebook that only exist in sprint documents (no CSV); the exact sentence or table row must still be in the document
_M3, _M5, _M6, _MID, _U33, _U53, _U83 = ("docs/weakness_memo_s3.md", "docs/weakness_memo_s5.md", "docs/weakness_memo_s6.md", "docs/midterm_results_report.md",
                                         "docs/us33_fix_summary.md", "docs/us53_fix_summary.md", "docs/us83_fix.md")
_F1B, _F1A = "macro-F1 0.504, bal.acc 0.507, F1 0.03", "macro-F1 0.574, bal.acc 0.565, F1 0.18"
_PROS = "RMSE -0.085 / -0.116 / -0.116 / -0.101 (all p < 0.001)"
_RES = "phone RF 0.358 -> 0.408, word RF 1.739 -> 1.985"
_W8 = "slope 0.200 -> 0.168, 0.342 -> 0.275"
_L2 = "fixed: L2 phone +0.090, L2 word +0.072 for that encoder"
_CTL = "0.717 for adult speakers and 0.597 for child/teen speakers"
_THR_A, _THR_B = "| default (0.5) | 0.307 | 0.430 | - | 0.124 |", "| per-group thresholds | 0.310 | 0.442 | +0.012 [-0.000, +0.022] | 0.132 |"
CASEBOOK_PROSE = [
    ("case.s3.mispron_f1_before", 0.03, _U33, _F1B, 2), ("case.s3.mispron_f1_after", 0.18, _U33, _F1A, 2),
    ("case.s3.l2_type_delta", 0.149, _U33, "+0.149 [+0.132, +0.163]", 3), ("case.s3.l2_type_lo", 0.132, _U33, "+0.149 [+0.132, +0.163]", 3),
    ("case.s3.l2_type_hi", 0.163, _U33, "+0.149 [+0.132, +0.163]", 3),
    ("case.s3.prosody_rmse_accuracy", -0.085, _U33, _PROS, 3), ("case.s3.prosody_rmse_fluency", -0.116, _U33, _PROS, 3),
    ("case.s3.prosody_rmse_prosodic", -0.116, _U33, _PROS, 3), ("case.s3.prosody_rmse_total", -0.101, _U33, _PROS, 3),
    ("case.s3.resample_phone_rf_before", 0.358, _U33, _RES, 3), ("case.s3.resample_phone_rf_after", 0.408, _U33, _RES, 3),
    ("case.s3.resample_word_rf_before", 1.739, _U33, _RES, 3), ("case.s3.resample_word_rf_after", 1.985, _U33, _RES, 3),
    ("case.s4.w2v_l2_phone_gain", 0.090, _MID, _L2, 3), ("case.s4.w2v_l2_word_gain", 0.072, _MID, _L2, 3),
    ("case.s5.loss_ratio_base", 5.35, _U53, "max epoch-to-epoch training-loss ratio 5.35 in base vs 0.86-0.98", 2),
    ("case.s5.loss_ratio_fixed_low", 0.86, _U53, "max epoch-to-epoch training-loss ratio 5.35 in base vs 0.86-0.98", 2),
    ("case.s5.loss_ratio_fixed_high", 0.98, _U53, "max epoch-to-epoch training-loss ratio 5.35 in base vs 0.86-0.98", 2),
    ("case.s5.val_gain_low", 0.006, _U53, "by 0.006-0.039 RMSE", 3), ("case.s5.val_gain_high", 0.039, _U53, "by 0.006-0.039 RMSE", 3),
    ("case.s5.test_loss_low", 0.007, _U53, "+0.007 to +0.033", 3), ("case.s5.test_loss_high", 0.033, _U53, "+0.007 to +0.033", 3),
    ("case.w8.word_slope_frozen", 0.200, _M5, _W8, 3), ("case.w8.word_slope_ft", 0.168, _M5, _W8, 3),
    ("case.w8.phone_slope_frozen", 0.342, _M5, _W8, 3), ("case.w8.phone_slope_ft", 0.275, _M5, _W8, 3),
    ("case.s6.sentence_heads_gradient_pct", 73, _MID, "sentence heads hold 73% of the gradient", 0),
    ("case.s8.control_f1_adult", 0.717, _U83, _CTL, 3), ("case.s8.control_f1_child", 0.597, _U83, _CTL, 3),
    ("case.s8.f2_target_error_change", 0.038, _U83, "+0.038 [+0.016, +0.061]", 3), ("case.s8.f2_target_error_lo", 0.016, _U83, "+0.038 [+0.016, +0.061]", 3),
    ("case.s8.f2_target_error_hi", 0.061, _U83, "+0.038 [+0.016, +0.061]", 3),
    ("case.s8.thr_gap_default", 0.124, _U83, _THR_A, 3), ("case.s8.thr_gap_per_group", 0.132, _U83, _THR_B, 3),
]


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
def build_registry() -> list[dict]:
    reg = []
    hd = "results/tables/multitask/us63_heads.csv"
    for cand, short in (("full", "MT-full"), ("gradnorm_a15", "MT-GN15")):
        for task in SO762:
            for col in ("st_test", "cand_test", "d_vs_st", "d_vs_st_lo", "d_vs_st_hi", "d_vs_st_p"):
                reg.append(raw_entry(f"mt.{short}.{task}.{col}", hd, {"candidate": cand, "task": task}, col))
    for task in SO762:
        reg.append(raw_entry(f"grad_share.{task}", "results/tables/multitask/us62_grads.csv", {"group": "so762", "task": task}, "share"))
    for col in ("st", "mt", "delta", "lo", "hi"):
        reg.append(raw_entry(f"transfer.phone_mispron_t1.0.{col}", "results/tables/multitask/us62_transfer.csv", {"group": "so762", "task": "phone_mispron_t1.0"}, col))
    ag = "results/tables/generalization/us81_age_gap.csv"
    for system in ("FT-base", "MT-GN15"):
        for task in SO762:
            for col in ("child_value", "adult_value", "adverse_gap", "lo", "hi", "p_raw"):
                reg.append(raw_entry(f"age_gap.{system}.{task}.{col}", ag, {"system": system, "task": task}, col))
    for task in SO762:
        reg.append(raw_entry(f"age_gap.MT-GN15.{task}.p_holm", ag, {"system": "MT-GN15", "task": task}, "p_holm"))
    ab = "results/tables/generalization/us82_ablation.csv"
    for cause in MAIN_CAUSES:
        for task in SO762:
            for col in ("delta_gap", "gap_lo", "gap_hi", "p_holm"):
                if not np.isnan(pd.read_csv(REPO / ab).query("task == @task and cause == @cause")[col].iloc[0]):
                    reg.append(raw_entry(f"ablation.{cause}.{task}.{col}", ab, {"task": task, "cause": cause}, col))
    for col in ("gap_control", "gap_fix", "gap_delta", "gap_lo", "gap_hi", "gap_p"):
        reg.append(raw_entry(f"us83.phone_mispron_t1.0.{col}", "results/tables/fix/us83_final_test.csv", {"task": "phone_mispron_t1.0"}, col))
    for col in ("test_before", "test_after", "d_vs_base", "d_vs_base_lo", "d_vs_base_hi"):
        reg.append(raw_entry(f"us53.sent_accuracy.{col}", "results/tables/finetune/us53_headline.csv", {"task": "sent_accuracy"}, col))
    for col in ("before_macro_f1", "after_macro_f1", "delta_macro_f1", "delta_macro_f1_lo", "delta_macro_f1_hi"):
        reg.append(raw_entry(f"us33.phone_mispron_t1.0.{col}", "results/tables/baseline/us33_before_after.csv",
                             {"task": "phone_mispron_t1.0", "model": "logreg", "fix": "cw+thr"}, col))
    for head in ("sent_accuracy", "sent_fluency", "sent_prosodic", "sent_total", "word_accuracy", "phone_score", "phone_mispron_t1.0"):
        for col in ("n", "max_abs_diff", "mean_abs_diff"):
            reg.append(raw_entry(f"parity.{head}.{col}", "results/tables/serving/parity_seed0.csv", {"head": head}, col, 3 if col != "n" else 0))
    for stat in align_summary().statistic:
        reg.append(raw_entry(f"align.{stat}", "results/final/tables/t6_align_summary.csv", {"statistic": stat}, "value"))
    for label, key in (("so762 sentence accuracy", "sentence"), ("so762 word accuracy (0-10)", "word"), ("so762 phone expert label (0/1/2)", "phone")):
        reg.append(raw_entry(f"data.so762.{key}.n", "results/tables/eda/so762_imbalance_summary.csv", {"Unnamed: 0": label}, "n", 0))
    for label, key in (("l2arctic phone correct vs error", "phone"), ("l2arctic word has error", "word"), ("l2arctic utterance has error", "utterance")):
        reg.append(raw_entry(f"data.l2arctic.{key}.n", "results/tables/eda/l2arctic_imbalance_summary.csv", {"Unnamed: 0": label}, "n", 0))
    hs = REPO / "results/tables/serving/heldout_replay_summary.csv"
    if hs.exists():                                                   # Check 1 (docs/us92_no_participants.md); absent until the replay has been run
        for stat in pd.read_csv(hs).statistic:
            reg.append(raw_entry(f"heldout.{stat}", "results/tables/serving/heldout_replay_summary.csv", {"statistic": stat}, "value"))
    ps = REPO / "results/tables/serving/planted_summary.csv"
    if ps.exists():                                                   # Check 2 (docs/us92_no_participants.md)
        for col in ("planted_target_phone_flagged", "planted_reads", "normal_target_phone_flagged", "normal_reads"):
            reg.append(raw_entry(f"planted.{col}", "results/tables/serving/planted_summary.csv", {"sub": "all"}, col, 0))
    cs, vs = REPO / "results/tables/serving/mismatch_summary.csv", REPO / "results/tables/serving/mismatch_validate_summary.csv"
    if cs.exists() and vs.exists():                                   # sentence-fit guard (docs/us92_no_participants.md, section 4)
        src = "results/tables/serving/mismatch_summary.csv"
        for col in ("matched_aligned", "mismatched_aligned"):
            reg.append(raw_entry(f"guard.cal.{col}", src, {"feature": "(counts)"}, col, 0))
        for col in ("auc", "threshold", "matched_flagged", "mismatched_flagged"):
            reg.append(raw_entry(f"guard.cal.{col}", src, {"feature": "min_phone_frac"}, col))
        for kind in ("matched", "mismatched"):
            for col, prec in (("aligned", 0), ("flagged_by_guard", 0), ("flagged_rate", 3)):
                reg.append(raw_entry(f"guard.val.{kind}.{col}", "results/tables/serving/mismatch_validate_summary.csv", {"kind": kind}, col, prec))
    for key, value, source, evidence in PROSE:
        reg.append(prose_entry(key, value, source, evidence))
    for key, value, source, evidence, prec in CASEBOOK_PROSE:
        reg.append(prose_entry(key, value, source, evidence, prec))
    return reg


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def _save(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    fig.savefig(out.with_suffix(".pdf"))


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    RF._style(plt)
    return plt


def fig_multitask(mt: pd.DataFrame, out: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=RF.MUTED, lw=1)
    off = {"MT-full": -0.16, "MT-GN15": 0.16}
    for system in ("MT-full", "MT-GN15"):
        d = mt[mt.candidate == system].set_index("task").reindex(SO762)
        for y, (task, r) in enumerate(d.iterrows()):
            sig = bool(r.improvement_lo_pct > 0 or r.improvement_hi_pct < 0)
            ax.hlines(y + off[system], r.improvement_lo_pct, r.improvement_hi_pct, color=RF.SERIES[system], lw=2, capstyle="round")
            ax.plot(r.improvement_pct, y + off[system], RF.MARKER[system], ms=8, mfc=RF.SERIES[system] if sig else "white", mec=RF.SERIES[system], mew=1.6,
                    label=system if y == 0 else None, zorder=3)
    ax.set_yticks(range(len(SO762)), SO762)
    ax.set_ylim(len(SO762) - 0.4, -0.6)
    ax.set_xlabel("one shared encoder vs seven separate models, % improvement (right = better, left = worse)", color=RF.MUTED, fontsize=8)
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    ax.set_title("Single-task vs multi-task, per head (95% speaker-bootstrap interval; filled = interval excludes 0)", loc="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    _save(fig, out)
    plt.close(fig)


def fig_age_gap(g: pd.DataFrame, out: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=RF.MUTED, lw=1)
    off = {"FT-base": -0.16, "MT-GN15": 0.16}
    for system in ("FT-base", "MT-GN15"):
        d = g[g.system == system].set_index("task").reindex(SO762)
        for y, (task, r) in enumerate(d.iterrows()):
            sig = bool(r.gap_lo_pct > 0 or r.gap_hi_pct < 0)
            ax.hlines(y + off[system], r.gap_lo_pct, r.gap_hi_pct, color=RF.SERIES[system], lw=2, capstyle="round")
            ax.plot(r.gap_pct, y + off[system], RF.MARKER[system], ms=8, mfc=RF.SERIES[system] if sig else "white", mec=RF.SERIES[system], mew=1.6,
                    label=system if y == 0 else None, zorder=3)
    ax.set_yticks(range(len(SO762)), SO762)
    ax.set_ylim(len(SO762) - 0.4, -0.6)
    ax.set_xlabel("child/teen error relative to adults, % of the adult value (right = child/teen worse)", color=RF.MUTED, fontsize=8)
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    ax.set_title("Child/teen vs adult gap on the test speakers (95% interval; filled = excludes 0, unadjusted)", loc="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    _save(fig, out)
    plt.close(fig)


def fig_ablation(ab: pd.DataFrame, out: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    titles = {"representation": "B to F: pretrained features", "fine-tuning": "F to FT-base: fine-tuning", "sharing (GradNorm)": "FT-base to MT-GN15: sharing"}
    for ax, cause in zip(axes, MAIN_CAUSES):
        d = ab[ab.cause == cause].set_index("task").reindex(SO762)
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=RF.MUTED, lw=1)
        for y, (task, r) in enumerate(d.iterrows()):
            sig = bool(r.gap_lo_pct > 0 or r.gap_hi_pct < 0)
            ax.hlines(y, r.gap_lo_pct, r.gap_hi_pct, color=RF.SERIES["B"], lw=2, capstyle="round")
            ax.plot(r.delta_gap_pct, y, "o", ms=8, mfc=RF.SERIES["B"] if sig else "white", mec=RF.SERIES["B"], mew=1.6, zorder=3)
        ax.set_title(titles[cause], loc="left", fontsize=9, fontweight="bold")
        ax.set_xlabel("change in the gap, % of adult value (left = gap narrower)", color=RF.MUTED, fontsize=7)
    axes[0].set_yticks(range(len(SO762)), SO762)
    axes[0].set_ylim(len(SO762) - 0.4, -0.6)
    fig.suptitle("What changes the child/teen gap? (95% interval; filled = excludes 0, unadjusted)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out)
    plt.close(fig)


def fig_weakness(w: pd.DataFrame, out: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(len(w), 1, figsize=(8.4, 1.0 * len(w) + 1.8), sharex=False)
    for ax, r in zip(axes, w.itertuples()):
        good = (r.better == "higher" and r.delta > 0) or (r.better == "lower" and r.delta < 0)
        ci_zero = r.lo <= 0 <= r.hi
        colour = RF.MUTED if ci_zero else (RF.SERIES["FT-base"] if good else RF.SERIES["F"])
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=RF.MUTED, lw=1)
        ax.hlines(0, r.lo, r.hi, color=colour, lw=2.5, capstyle="round")
        ax.plot(r.delta, 0, "o", ms=9, color=colour, mec="white", mew=1.2, zorder=3)
        ax.set_yticks([])
        ax.set_title(f"{r.case}: {r.metric}, {r.better} is better (before {r.before:.3f}, after {r.after:.3f})", loc="left", fontsize=8.5)
        ax.margins(x=0.25)
    fig.suptitle("Effect of each fix, after minus before (95% interval; grey = interval includes 0, green = improved, orange = worse)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out)
    plt.close(fig)


def fig_grad_shares(out: Path) -> None:
    plt = _plt()
    g = pd.read_csv(T / "multitask" / "us62_grads.csv")
    g = g[g.group == "so762"].set_index("task").reindex(SO762)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.grid(axis="x", visible=False)
    colours = [RF.SERIES["F"] if d == "starved" else RF.SERIES["B"] for d in g.dominance]
    ax.bar(range(len(g)), g.share, color=colours, width=0.62)
    ax.axhline(1 / len(g), color=RF.MUTED, lw=1, ls="--")
    ax.text(len(g) - 0.5, 1 / len(g) + 0.006, "equal share (1/7)", ha="right", fontsize=8, color=RF.MUTED)
    for x, v in enumerate(g.share):
        ax.text(x, v + 0.006, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(g)), [t.replace("_", "\n", 1) for t in g.index], fontsize=8)
    ax.set_ylabel("share of the shared encoder's gradient", color=RF.MUTED, fontsize=8)
    ax.set_title("Who steers the shared encoder (equal-weight multi-task, orange = starved head)", loc="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    _save(fig, out)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def build_all(tdir: Path, out: Path, with_figures: bool = True) -> list[dict]:
    mt, gap, ab, wk = multitask_table(), age_gap_table(), ablation_table(), weakness_table()
    mt.to_csv(tdir / "t3_multitask.csv", index=False)
    gap.to_csv(tdir / "t4_age_gap.csv", index=False)
    ab.to_csv(tdir / "t4_ablation.csv", index=False)
    wk.to_csv(tdir / "t5_weakness.csv", index=False)
    pd.read_csv(T / "serving" / "parity_seed0.csv").to_csv(tdir / "t6_parity.csv", index=False)
    align_summary().to_csv(tdir / "t6_align_summary.csv", index=False)
    if with_figures:
        fdir = out / "figures"
        fig_multitask(mt, fdir / "f3_multitask")
        fig_age_gap(gap, fdir / "f4_age_gap")
        fig_ablation(ab, fdir / "f5_ablation")
        fig_weakness(wk, fdir / "f6_weakness")
        fig_grad_shares(fdir / "f7_grad_shares")
    return build_registry()
