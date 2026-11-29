"""
US 11.1 - external benchmark: our test PCCs against the published GOPT results on the same official SpeechOcean762 test split.

    python -m src.evaluation.report_external              # -> results/final/tables/t7_external*.csv and figures/f8_external.{png,pdf}
    python -m src.evaluation.report_final                 # also calls build_all() below and adds the numbers to results/final/numbers.json

Reads saved tables only (numpy / pandas / matplotlib; the bundle cross-check also needs the prediction bundles):
    results/tables/generalization/us81_slices.csv   our test PCC and 95% speaker-bootstrap interval, per system and task (family "all")
    results/tables/external/gopt_published.csv      published values: paper, table, date checked, verbatim row (nothing is typed from memory)
    results/final/tables/t1_ladder.csv              our phone-score RMSE and interval (for the MSE row)

Why GOPT: it is the multi-aspect, multi-granularity baseline named in the project proposal, it reports Pearson correlation (PCC) at phone, word and utterance
level on the official SpeechOcean762 train/test split, and its Librispeech row uses a public acoustic model. The "PAII-A" and "PAII-B" rows use a
proprietary acoustic model, which the paper itself says cannot be directly compared, so they are not used here.

Same test set: the paper's test set has 2,500 utterances, 15,967 words and 47,369 phones, which are exactly the numbers of rows we score
(`same_test_set` in the comparison table is checked, and a test fails if it is ever False).

Comparison rule (fixed before the table was built, docs/sprint11_plan.md US 11.1):
    ours_better          the published value lies outside our 95% interval, on the side where ours is better
    ref_better           the published value lies outside our 95% interval, on the side where the published system is better
    not_distinguishable  the published value lies inside our 95% interval
It is a conservative, unpaired comparison. Our interval is speaker-bootstrap uncertainty from the finite test set; the published system's own run-to-run
spread (mean +/- SD over 5 seeds) is a different kind of uncertainty and is shown beside it, not combined with it. Predictions of the published system
are not available, so no paired test is possible. Our predictions are a 3-seed average; the paper reports a mean over 5 runs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import metrics as M
from src.evaluation import report_final as RF

REPO = RF.REPO
T = RF.TABLES
PUBLISHED = T / "external" / "gopt_published.csv"
SLICES = T / "generalization" / "us81_slices.csv"
SYSTEMS = ["B", "F", "FT-base", "MT-GN15"]
OURS = "MT-GN15"
GOPT = "GOPT (Librispeech)"
TASKS = ["sent_accuracy", "sent_fluency", "sent_prosodic", "sent_total", "word_accuracy", "phone_score"]
LEVEL = {"sent_accuracy": "utterance", "sent_fluency": "utterance", "sent_prosodic": "utterance", "sent_total": "utterance",
         "word_accuracy": "word", "phone_score": "phone"}
LABEL = {"sent_accuracy": "Sentence accuracy", "sent_fluency": "Sentence fluency", "sent_prosodic": "Sentence prosody", "sent_total": "Sentence total",
         "word_accuracy": "Word accuracy", "phone_score": "Phone score"}
VERDICT_TEXT = {"not_distinguishable": "not distinguishable", "ref_better": "GOPT higher", "ours_better": "ours higher"}
TOL_POINT = 1e-3
REQUIRED = ["system", "acoustic_model", "level", "label", "metric", "mean", "sd", "n_runs", "compared_to", "test_items", "items_unit", "paper", "table",
            "verified_on", "verbatim_row"]


# --------------------------------------------------------------------------- #
# pure helpers (unit-tested)
# --------------------------------------------------------------------------- #
def verdict(lo: float, hi: float, ref: float, higher_is_better: bool) -> str:
    """Our 95% interval [lo, hi] against one published value `ref` (see the comparison rule in the module docstring)."""
    if lo <= ref <= hi:
        return "not_distinguishable"
    ref_above = ref > hi
    ref_better = ref_above if higher_is_better else not ref_above
    return "ref_better" if ref_better else "ours_better"


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def published_table(path: Path = PUBLISHED) -> pd.DataFrame:
    """The published values, validated: every row must say where it came from and when it was checked."""
    df = pd.read_csv(path, dtype={"verified_on": str, "compared_to": str})
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss:
        raise ValueError(f"{path.name}: missing columns {miss}")
    if df[["paper", "table", "verified_on", "verbatim_row", "mean", "sd", "n_runs", "test_items"]].isna().any().any():
        raise ValueError(f"{path.name}: every row needs paper, table, verified_on, verbatim_row, mean, sd, n_runs and test_items")
    used = df[df.compared_to.notna()]
    if used.duplicated(["compared_to", "metric"]).any():
        raise ValueError(f"{path.name}: two rows for the same (compared_to, metric)")
    for t in TASKS:
        if not ((used.compared_to == t) & (used.metric == "pcc")).any():
            raise ValueError(f"{path.name}: no PCC row compared to {t}")
    return df


def our_pcc_table(check_bundles: bool = True) -> pd.DataFrame:
    """Our test PCC per system and task, with the stored 95% speaker-bootstrap interval; the point value is re-computed from the prediction bundle."""
    s = pd.read_csv(SLICES)
    s = s[(s.family == "all") & (s.group == "all") & (s.metric == "pcc") & s.system.isin(SYSTEMS) & s.task.isin(TASKS)]
    out = s[["task", "system", "value", "lo", "hi", "n_rows", "n_speakers"]].rename(columns={"n_rows": "n_items"}).reset_index(drop=True)
    if len(out) != len(TASKS) * len(SYSTEMS):
        raise ValueError(f"us81_slices.csv: expected {len(TASKS) * len(SYSTEMS)} PCC rows, found {len(out)}")
    if check_bundles:
        from src.evaluation import report_us71_pairs as RP
        for r in out.itertuples():
            b = RP.load_bundle(r.system, r.task)
            if b is None:
                raise FileNotFoundError(f"missing bundle {RP.bundle_path(r.system, r.task)}")
            point = M.fast_reg(b["y"], b["pred"])["pcc"]
            if abs(point - r.value) > TOL_POINT:
                raise ValueError(f"{r.system} {r.task}: bundle gives PCC {point:.4f} but us81_slices.csv says {r.value:.4f}")
    return out


def external_table(ours: pd.DataFrame, pub: pd.DataFrame) -> pd.DataFrame:
    """Long table (task x system) of PCC: our four systems with their bootstrap interval, GOPT with its published mean +/- 1 SD."""
    rows = []
    for task in TASKS:
        for system in SYSTEMS:
            r = ours[(ours.task == task) & (ours.system == system)].iloc[0]
            rows.append({"task": task, "level": LEVEL[task], "metric": "pcc", "system": system, "value": r.value, "lo": r.lo, "hi": r.hi,
                         "spread": "95% speaker bootstrap on the test speakers", "n_items": int(r.n_items)})
        g = pub[(pub.compared_to == task) & (pub.metric == "pcc")].iloc[0]
        rows.append({"task": task, "level": LEVEL[task], "metric": "pcc", "system": GOPT, "value": g["mean"], "lo": g["mean"] - g.sd, "hi": g["mean"] + g.sd,
                     "spread": f"mean +/- 1 SD over {int(g.n_runs)} seeds (published, {g.table})", "n_items": int(g.test_items)})
    return pd.DataFrame(rows)


def compare_table(ours: pd.DataFrame, pub: pd.DataFrame, ladder: pd.DataFrame) -> pd.DataFrame:
    """MT-GN15 against GOPT (Librispeech): six PCC rows plus phone-score MSE (MSE = RMSE squared, interval endpoints squared)."""
    rows = []
    for task in TASKS:
        o = ours[(ours.task == task) & (ours.system == OURS)].iloc[0]
        g = pub[(pub.compared_to == task) & (pub.metric == "pcc")].iloc[0]
        rows.append(_cmp_row(task, "pcc", True, o.value, o.lo, o.hi, g, int(o.n_items)))
    g = pub[(pub.compared_to == "phone_score") & (pub.metric == "mse")].iloc[0]
    n_phone = int(ours[(ours.task == "phone_score") & (ours.system == OURS)].n_items.iloc[0])
    l = ladder[(ladder.task == "phone_score") & (ladder.system == OURS)].iloc[0]
    rows.append(_cmp_row("phone_score_mse", "mse", False, l.test ** 2, l.lo ** 2, l.hi ** 2, g, n_phone))
    return pd.DataFrame(rows)


def _cmp_row(task, metric, higher_better, ours, lo, hi, g, n_ours) -> dict:
    diff = ours - g["mean"]
    return {"task": task, "metric": metric, "better": "higher" if higher_better else "lower", "ours_system": OURS, "ours": ours, "ours_lo": lo,
            "ours_hi": hi, "gopt": g["mean"], "gopt_sd": g.sd, "diff": diff, "ours_point_better": bool(diff > 0 if higher_better else diff < 0),
            "gopt_in_interval": bool(lo <= g["mean"] <= hi), "verdict": verdict(lo, hi, g["mean"], higher_better),
            "n_items_ours": n_ours, "n_items_paper": int(g.test_items), "same_test_set": bool(n_ours == int(g.test_items))}


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
def _entry(key: str, df: pd.DataFrame, where: dict, column: str, source: str, precision: int = 3) -> dict:
    mask = np.ones(len(df), bool)
    for k, v in where.items():
        mask &= (df[k] == v).to_numpy()
    if mask.sum() != 1:
        raise ValueError(f"{key}: {mask.sum()} rows match {where} in {source}")
    return {"key": key, "value": round(float(df.loc[mask, column].iloc[0]), precision), "source": source, "where": where, "column": column,
            "precision": precision}


def build_registry(ext: pd.DataFrame, cmp: pd.DataFrame) -> list[dict]:
    reg = []
    src_e, src_c = "results/final/tables/t7_external.csv", "results/final/tables/t7_external_compare.csv"
    for task in TASKS:
        for system in SYSTEMS + [GOPT]:
            for col in ("value", "lo", "hi"):
                reg.append(_entry(f"ext.pcc.{task}.{system}.{col}", ext, {"task": task, "system": system}, col, src_e))
    for task in cmp.task:
        for col in ("ours", "ours_lo", "ours_hi", "gopt", "gopt_sd", "diff"):
            reg.append(_entry(f"ext.cmp.{task}.{col}", cmp, {"task": task}, col, src_c))
    return reg


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
def fig_external(ext: pd.DataFrame, cmp: pd.DataFrame, out: Path) -> None:
    from matplotlib.lines import Line2D
    from src.evaluation import report_final_extra as EX
    plt = EX._plt()
    slots = SYSTEMS + [GOPT]
    offs = np.linspace(-0.34, 0.34, len(slots))
    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    ax.grid(axis="y", visible=False)
    for yi, task in enumerate(TASKS):
        for off, system in zip(offs, slots):
            r = ext[(ext.task == task) & (ext.system == system)].iloc[0]
            y = yi + off
            if system == GOPT:
                ax.hlines(y, r.lo, r.hi, color=RF.INK, lw=2, zorder=2)
                ax.plot(r.value, y, "*", color=RF.INK, mec="white", mew=0.8, ms=13, zorder=4)
            else:
                main = system == OURS
                ax.hlines(y, r.lo, r.hi, color=RF.SERIES[system], lw=2.2 if main else 1.3, alpha=1.0 if main else 0.5, zorder=2, capstyle="round")
                ax.plot(r.value, y, RF.MARKER[system], color=RF.SERIES[system], mec="white", mew=1.1, ms=8 if main else 6, alpha=1.0 if main else 0.75, zorder=3)
        v = cmp[cmp.task == task].iloc[0].verdict
        ax.text(1.015, yi, VERDICT_TEXT[v], transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=RF.INK if v != "not_distinguishable" else RF.MUTED,
                fontweight="bold" if v != "not_distinguishable" else "normal")
    for yb in (3.5, 4.5):
        ax.axhline(yb, color=RF.GRID, lw=1.2)
    ax.set_yticks(range(len(TASKS)), [LABEL[t] for t in TASKS])
    ax.set_ylim(len(TASKS) - 0.4, -0.6)
    ax.set_xlim(0.1, 0.9)
    ax.set_xlabel("Pearson correlation with expert scores on the official test split (higher is better)", color=RF.MUTED, fontsize=8.5)
    handles = [Line2D([], [], marker=RF.MARKER[s], color=RF.SERIES[s], mec="white", ms=7, lw=1.5, label={"MT-GN15": "MT-GN15 (served model)"}.get(s, s)) for s in SYSTEMS]
    handles.append(Line2D([], [], marker="*", color=RF.INK, mec="white", ms=12, lw=1.5, label="GOPT, Librispeech (published)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=5, frameon=False, fontsize=8)
    fig.suptitle("Our PCC against published GOPT on the same test items\n(ours: 95% speaker-bootstrap interval; GOPT: mean ± 1 SD over 5 seeds)", x=0.01, ha="left", fontsize=10.5)
    fig.text(0.99, 0.945, "verdict for MT-GN15", ha="right", fontsize=8, color=RF.MUTED)
    fig.subplots_adjust(left=0.16, right=0.80, top=0.86, bottom=0.19)
    EX._save(fig, out)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def build_all(tdir: Path, out: Path, with_figures: bool = True) -> list[dict]:
    """Write t7_external.csv, t7_external_compare.csv and figure F8; return the registry entries (called by report_final.main)."""
    pub = published_table()
    ours = our_pcc_table()
    ext = external_table(ours, pub)
    lpath = tdir / "t1_ladder.csv"
    ladder = pd.read_csv(lpath if lpath.exists() else RF.FINAL / "tables" / "t1_ladder.csv")   # standalone run with --out elsewhere
    cmp = compare_table(ours, pub, ladder)
    if not cmp.same_test_set.all():
        raise ValueError("our test items differ from the published test set:\n" + cmp[["task", "n_items_ours", "n_items_paper"]].to_string())
    tdir.mkdir(parents=True, exist_ok=True)
    ext.to_csv(tdir / "t7_external.csv", index=False)
    cmp.to_csv(tdir / "t7_external_compare.csv", index=False)
    if with_figures:
        fig_external(ext, cmp, out / "figures" / "f8_external")
    return build_registry(ext, cmp)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="US 11.1 external benchmark tables and figure F8 (the registry is written by report_final)")
    ap.add_argument("--out", default=None, help="output directory (default results/final)")
    ap.add_argument("--no-fig", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else RF.FINAL
    reg = build_all(out / "tables", out, with_figures=not a.no_fig)
    cmp = pd.read_csv(out / "tables" / "t7_external_compare.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(cmp[["task", "ours", "ours_lo", "ours_hi", "gopt", "gopt_sd", "diff", "verdict", "same_test_set"]].round(3).to_string(index=False))
    print(f"[report_external] {len(reg)} registry entries (run report_final to add them to numbers.json)")


if __name__ == "__main__":
    main()
