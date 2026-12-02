"""
US 11.9 - Sprint 11 tables T8 and T9, figures F9 and F10, and their registry entries.

    python -m src.evaluation.report_sprint11              # -> results/final/tables/t8_*.csv, t9_*.csv and figures f9_*, f10_* (needs us119_composite_own.csv)
    python -m src.evaluation.report_final                 # also calls build_all() below and adds the numbers to results/final/numbers.json

Only reads saved Sprint 11 tables (results/tables/s11/*, results/tables/external/gopt_published.csv). Nothing is retrained or re-evaluated.

    T8  word / phone / mispronunciation heads: MT-GN15 and the US 11.5 composite (`ctxgop_wp`) side by side on the test set, the paired difference
        (US 11.5 test, Holm over the registered family H7), the composite's own interval (us119_composite_own.csv, same predictions) and, for word and
        phone score, the published GOPT value with the T7 verdict rule. Composite word PCC above GOPT is claimed only if the verdict says so.
    T9  one row per Sprint 11 question (US 11.2 to 11.6): what the pre-registered rule asked, the numbers before and after, whether it was adopted and whether
        it is served in the demo. Negative results are rows like any other.
    F9  the two calibration maps of US 11.3 for word accuracy against the identity line (no map was adopted).
    F10 composite minus MT-GN15 per head on the test set with 95% paired intervals.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import report_external as EXT
from src.evaluation import report_final as RF
from src.evaluation import report_final_extra as EX

REPO = RF.REPO
S11 = RF.TABLES / "s11"
HEADS = ["word_accuracy", "phone_score", "phone_mispron_t1.0"]
GOPT_ROW = {"word_accuracy": "word_accuracy", "phone_score": "phone_score"}
OWN = S11 / "us119_composite_own.csv"
SRC_C = "results/tables/s11/us114_C_summary.csv"
SRC_T8, SRC_T9 = "results/final/tables/t8_word_phone_heads.csv", "results/final/tables/t9_sprint11_decisions.csv"
COMPOSITE = "composite (ctxgop_wp)"


def heads_table(test: pd.DataFrame, own: pd.DataFrame, pub: pd.DataFrame) -> pd.DataFrame:
    """One row per head: reference, composite, paired difference, the composite's own interval and the GOPT verdict where GOPT reports the metric."""
    g = pub[(pub.system == "GOPT") & (pub.metric == "pcc")].set_index("compared_to")
    rows = []
    for t in test.itertuples():
        o = own[(own["head"] == t.head) & (own.system == COMPOSITE)]
        r = own[(own["head"] == t.head) & (own.system == "MT-GN15 (3-seed)")]
        if len(o) != 1 or len(r) != 1:
            raise ValueError(f"{OWN.name}: expected one row each for the composite and MT-GN15 on {t.head}")
        o, r = o.iloc[0], r.iloc[0]
        gopt, sd, verdict = (math.nan, math.nan, "")
        if t.head in GOPT_ROW:
            gopt, sd = float(g.loc[GOPT_ROW[t.head], "mean"]), float(g.loc[GOPT_ROW[t.head], "sd"])
            verdict = EXT.verdict(float(o["lo"]), float(o["hi"]), gopt, True)
        rows.append({"head": t.head, "metric": t.metric, "n_seeds": t.n_seeds, "ref": t.ref, "ref_lo": r["lo"], "ref_hi": r["hi"], "cand": t.cand,
                     "cand_lo": o["lo"], "cand_hi": o["hi"], "delta": t.delta, "lo": t.lo, "hi": t.hi, "p_holm": t.p_holm, "reading": t.reading,
                     "gopt": gopt, "gopt_sd": sd, "verdict_vs_gopt": verdict})
    df = pd.DataFrame(rows)
    for col in ("ref", "cand"):                                    # the own-interval script and the US 11.5 test use the same predictions: the point values must agree
        own_v = {h: float(own[(own["head"] == h) & (own.system == (COMPOSITE if col == "cand" else "MT-GN15 (3-seed)"))]["value"].iloc[0]) for h in df["head"]}
        bad = [h for h in df["head"] if abs(own_v[h] - float(df.loc[df["head"] == h, col].iloc[0])) > 1e-6]
        if bad:
            raise ValueError(f"{OWN.name} and us115_test.csv disagree on the {col} point value for {bad}: they must be the same predictions")
    return df


def _row(df: pd.DataFrame, **where) -> pd.Series:
    m = np.ones(len(df), bool)
    for k, v in where.items():
        m &= (df[k] == v).to_numpy()
    if m.sum() != 1:
        raise ValueError(f"expected one row for {where}, found {int(m.sum())}")
    return df[m].iloc[0]


def decisions_table() -> pd.DataFrame:
    op = pd.read_csv(S11 / "us112_operating_points.csv")
    rows = []

    def add(uid, question, rule, metric, before, after, delta, lo, hi, p_holm, adopted, served, reading):
        rows.append({"id": uid, "question": question, "rule": rule, "metric": metric, "before": before, "after": after, "delta": delta, "lo": lo, "hi": hi,
                     "p_holm": p_holm, "adopted": adopted, "served": served, "reading": reading})

    for level, label in (("phone_flag", "phone flag threshold 0.5 -> 0.075"), ("word_practice", "word 'needs practice' cut 5 -> 9.6")):
        cur, new = _row(op, level=level, rule="current"), _row(op, level=level, rule="new")
        d = op[(op.level == level) & op.rule.isna()].iloc[0]
        add(f"us112_{level}", f"US 11.2: {label}", "F2 on validation, then one test look with a paired speaker bootstrap", "F2 on test", cur.f2, new.f2, d.f2_delta,
            d.f2_delta_lo, d.f2_delta_hi, d.p_holm, True, True, "better" if d.holm_significant else "no significant change")
    sel = pd.read_csv(S11 / "us113_selection.csv")
    word = sel[sel["head"] == "word_accuracy"]
    best = word.sort_values("bias_reduction", ascending=False).iloc[0]
    add("us113_word_map", "US 11.3: a calibration map for word accuracy (isotonic or variance matching)", "30% less low-bin bias at most 5% more RMS, on validation",
        "low-bin bias (validation)", best.val_before_low_bias, best.val_after_low_bias, best.bias_reduction, math.nan, math.nan, math.nan, False, False,
        "not adopted: best map (" + best["map"] + ") did not meet the rule")
    a = pd.read_csv(S11 / "us114_A_test.csv")
    mt, fu = _row(a, system="mt"), _row(a, system="fusion")
    add("us114_fusion", "US 11.4: fuse the recognizer (GOP, mismatch) with the MT-GN15 flag", "+0.01 macro-F1 on leave-one-speaker-out validation, then H6 on test",
        "macro-F1 on test", mt.macro_f1, fu.macro_f1, fu.h6_delta_macro_f1, fu.h6_lo, fu.h6_hi, fu.h6_p, True, False, "better (small); not served, recognizer shown as 'heard as' only")
    t = pd.read_csv(S11 / "us115_test.csv")
    w = _row(t, head="word_accuracy")
    add("us115_composite_word", "US 11.5: context head + recognizer features for word accuracy (post-hoc candidate ctxgop_wp)", "+0.01 PCC on validation without a head worse by 2%, one test look, Holm over H7",
        "word PCC on test", w.ref, w.cand, w.delta, w.lo, w.hi, w.p_holm, True, False, w.reading)
    cc = json.loads((S11 / "us116_decision.json").read_text())["variants"]
    best_v = max(cc, key=lambda k: cc[k]["summed_gain"])
    add("us116_ccc", "US 11.6: concordance (CCC) loss on word and phone heads", "slope gain 0.05 on validation without RMS worse by 3%",
        "summed slope gain (validation)", math.nan, math.nan, cc[best_v]["summed_gain"], math.nan, math.nan, math.nan, False, False, f"not adopted: best variant {best_v} did not meet the rule")
    return pd.DataFrame(rows)


def build_registry(heads: pd.DataFrame, dec: pd.DataFrame) -> list[dict]:
    reg = []
    for h in heads["head"]:
        for col in ("ref", "ref_lo", "ref_hi", "cand", "cand_lo", "cand_hi", "delta", "lo", "hi", "p_holm"):
            reg.append(EXT._entry(f"s11.heads.{h}.{col}", heads, {"head": h}, col, SRC_T8))
        if h in GOPT_ROW:
            for col in ("gopt", "gopt_sd"):
                reg.append(EXT._entry(f"s11.heads.{h}.{col}", heads, {"head": h}, col, SRC_T8))
    for r in dec.itertuples():
        for col in ("before", "after", "delta", "lo", "hi", "p_holm"):
            if not pd.isna(getattr(r, col)):
                reg.append(EXT._entry(f"s11.dec.{r.id}.{col}", dec, {"id": r.id}, col, SRC_T9))
    return reg


# --------------------------------------------------------------------------- #
def recognizer_registry() -> list[dict]:
    """US 11.4 phoneme-recognizer planted-read counts (the Demo 3 slide): 18 planted reads and 18 normal reads, six speakers, three reads each.

    target_mt = the main model flagged the target phone; target_mismatch = the recognizer heard something other than the expected sound there;
    target_heard_planted = it heard exactly the planted sound (e.g. T for TH in "three").
    """
    df = pd.read_csv(S11 / "us114_C_summary.csv")
    reg = []
    for sub, cond in (("all", "planted"), ("all", "normal"), ("s4", "planted")):
        for col in ("reads", "target_mt", "target_mismatch", "target_heard_planted"):
            reg.append(EXT._entry(f"s11.recognizer.{cond}.{sub}.{col}", df, {"sub": sub, "condition": cond}, col, SRC_C, precision=0))
    return reg


def fig_calibration_maps(out: Path) -> None:
    from src.evaluation import s11_calibration as CAL
    plt = EX._plt()
    maps = json.loads((S11 / "us113_maps.json").read_text())["maps"]["word_accuracy"]
    x = np.linspace(0, 10, 201)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 10], [0, 10], color=RF.MUTED, lw=1, ls="--", label="identity (no map)")
    ax.plot(x, CAL.apply_map(maps["isotonic"], x), color="#0072b2", lw=1.6, label="isotonic map")
    ax.plot(x, CAL.apply_map(maps["varmatch"], x), color="#d55e00", lw=1.6, label="variance matching")
    ax.set_xlabel("model word-accuracy score")
    ax.set_ylabel("score after the map")
    ax.set_title("US 11.3: maps tried on validation, none adopted", fontsize=9, color=RF.INK)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    EX._save(fig, out)
    plt.close(fig)


def fig_composite_forest(heads: pd.DataFrame, out: Path) -> None:
    plt = EX._plt()
    labels = {"word_accuracy": "Word accuracy (PCC)", "phone_score": "Phone score (PCC)", "phone_mispron_t1.0": "Mispronunciation (macro-F1)"}
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    ax.axvline(0, color=RF.MUTED, lw=1)
    for i, r in enumerate(heads.itertuples()):
        sig = r.reading == "better"
        ax.plot([r.lo, r.hi], [i, i], color=RF.INK, lw=1.6)
        ax.plot([r.delta], [i], "o", color=RF.INK, mfc=RF.INK if sig else "white", ms=6)
    ax.set_yticks(range(len(heads)))
    ax.set_yticklabels([labels[h] for h in heads["head"]])
    ax.invert_yaxis()
    ax.set_xlabel("composite minus MT-GN15, test set, 95% paired speaker bootstrap (right = better)", fontsize=8, color=RF.MUTED)
    ax.annotate("filled = significant after Holm (H7); hollow = not", (1.0, 1.04), xycoords="axes fraction", ha="right", fontsize=8, color=RF.MUTED)
    fig.tight_layout()
    EX._save(fig, out)
    plt.close(fig)


def build_all(tdir: Path, out: Path, with_figures: bool = True) -> list[dict]:
    if not OWN.exists():
        raise SystemExit(f"{OWN} is missing: run `python -m src.evaluation.s11_composite_own` first (needs the US 11.5 prediction bundles).")
    heads = heads_table(pd.read_csv(S11 / "us115_test.csv"), pd.read_csv(OWN), EXT.published_table())
    dec = decisions_table()
    tdir.mkdir(parents=True, exist_ok=True)
    heads.to_csv(tdir / "t8_word_phone_heads.csv", index=False)
    dec.to_csv(tdir / "t9_sprint11_decisions.csv", index=False)
    if with_figures:
        fig_calibration_maps(out / "figures" / "f9_calibration_maps")
        fig_composite_forest(heads, out / "figures" / "f10_composite_forest")
    return build_registry(heads, dec) + recognizer_registry()


def main(argv=None) -> None:
    out = RF.FINAL
    reg = build_all(out / "tables", out)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(pd.read_csv(out / "tables" / "t8_word_phone_heads.csv").round(3).to_string(index=False))
        print(pd.read_csv(out / "tables" / "t9_sprint11_decisions.csv")[["id", "before", "after", "delta", "lo", "hi", "adopted", "served", "reading"]].round(3).to_string(index=False))
    print(f"[report_sprint11] {len(reg)} registry entries (run report_final to add them to numbers.json)")


if __name__ == "__main__":
    main()
