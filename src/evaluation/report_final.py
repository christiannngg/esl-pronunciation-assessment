"""
US 10.1a - final tables, figures and the number registry for the video, slides and README (aggregation only: nothing is retrained, no earlier file is modified).

    python -m src.evaluation.report_final                # -> results/final/{tables,figures}/ and results/final/numbers.json
    python -m src.evaluation.report_final --no-fig       # tables and registry only
    python -m src.evaluation.report_final --out /tmp/x   # write somewhere else (the inputs are only ever read)

Reads the saved sprint tables and the prediction bundles in results/analysis/us71 (numpy / pandas / matplotlib only, runs on a laptop).
The only thing it computes that no sprint stored is a 95% speaker-bootstrap interval for every system of the ladder (B, F, MT-GN15 had none), with the same
n_boot and seed as configs/baseline.yaml `bootstrap`; the point estimate recomputed from each bundle must equal the stored sprint number (tolerance 1e-3).

Headline family for multiple-comparison correction (declared in docs/us101_inventory.md section 3 before this table existed):
    H1  B vs FT-base on the 9 tasks         Holm across 9 p-values
    H2  FT-base vs MT-GN15 on the 7 SO762 tasks   Holm across 7 p-values
Everything else is exploratory and unadjusted. Bootstrap p-values have a resolution of 1/n_boot, so p = 0 is reported as p < 1/n_boot and floored to that
value before Holm.

numbers.json: every number the slides or script may quote, with source file, filter, column and precision. check_registry() re-reads each source and
asserts equality at the stated precision (tests/test_report_final.py runs it).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import metrics as M
from src.evaluation import report_us71 as R71
from src.evaluation import report_us71_pairs as RP

REPO = Path(__file__).resolve().parents[2]
TABLES = REPO / "results" / "tables"
FINAL = REPO / "results" / "final"
LADDER = ["B", "F", "FT-base", "MT-GN15", "MT-full"]
H1 = ("H1", "B", "FT-base", R71.TASKS)
H2 = ("H2", "FT-base", "MT-GN15", R71.SO762)
TOL_POINT = 1e-3


def _bootstrap_cfg() -> tuple[int, int]:
    import yaml
    cfg = yaml.safe_load((REPO / "configs" / "baseline.yaml").read_text())["bootstrap"]
    return int(cfg["n_boot"]), int(cfg["seed"])


# --------------------------------------------------------------------------- #
# pure helpers (unit-tested)
# --------------------------------------------------------------------------- #
def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values, monotone, capped at 1, returned in the input order."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def improvement(task: str, delta: float, base: float) -> float:
    """Signed relative improvement of system b over a, in percent of a's value: positive = b is better (lower RMSE or higher macro-F1)."""
    sign = -1.0 if R71.kind_of(task) == "reg" else 1.0
    return sign * 100.0 * delta / base


def significant(lo: float, hi: float) -> bool:
    return lo > 0 or hi < 0


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def ladder_table(n_boot: int, seed: int) -> pd.DataFrame:
    """Long table task x system: stored test number plus a speaker-bootstrap interval recomputed from the prediction bundle."""
    stored = pd.read_csv(TABLES / "midterm" / "us71_systems.csv")
    rows = []
    for task in R71.TASKS:
        for system in LADDER:
            s = stored[(stored.task == task) & (stored.system == system)]
            if s.empty:
                continue
            b = RP.load_bundle(system, task)
            if b is None:
                raise FileNotFoundError(f"missing bundle {RP.bundle_path(system, task)} (export it first: see report_us71_pairs)")
            fn, key = RP.metric_fn(task, b["y"], b["pred"])
            point = float(fn(b["y"], b["pred"])[key])
            test = float(s.test.iloc[0])
            if abs(point - test) > TOL_POINT:
                raise ValueError(f"{system} {task}: bundle gives {point:.4f} but the sprint table says {test:.4f}")
            lo, hi = M.speaker_bootstrap(b["speaker"], b["y"], b["pred"], fn, n_boot=n_boot, seed=seed)[key]
            rows.append({"task": task, "metric": key, "system": system, "test": test, "lo": lo, "hi": hi,
                         "n_seeds": int(s.n_seeds.iloc[0]), "ci": f"speaker bootstrap n_boot={n_boot} seed={seed} (recomputed from bundle)"})
    return pd.DataFrame(rows)


def headline_table(n_boot: int) -> pd.DataFrame:
    """H1 and H2 with Holm-adjusted p-values (family-wise within each family), plus relative improvement for the forest plot."""
    pairs = pd.read_csv(TABLES / "midterm" / "us71_pairs.csv").dropna(subset=["delta"])
    systems = pd.read_csv(TABLES / "midterm" / "us71_systems.csv")
    out = []
    for fam, a, b, tasks in (H1, H2):
        sub = pairs[(pairs.a == a) & (pairs.b == b) & pairs.task.isin(tasks)].set_index("task").reindex(list(tasks))
        if sub.delta.isna().any():
            raise ValueError(f"{fam}: missing paired rows for {list(sub.index[sub.delta.isna()])}")
        floor = 1.0 / n_boot
        p_used = np.maximum(sub.p.to_numpy(float), floor)
        padj = holm(p_used)
        for (task, r), p_h in zip(sub.iterrows(), padj):
            base = float(systems[(systems.task == task) & (systems.system == a)].test.iloc[0])
            out.append({"family": fam, "task": task, "a": a, "b": b, "delta": r.delta, "lo": r.lo, "hi": r.hi, "p_raw": r.p,
                        "p_floored": max(r.p, floor), "p_holm": p_h, "ci_excludes_zero": significant(r.lo, r.hi),
                        "holm_significant": bool(p_h < 0.05), "improvement_pct": improvement(task, r.delta, base),
                        "improvement_lo_pct": min(improvement(task, r.lo, base), improvement(task, r.hi, base)),
                        "improvement_hi_pct": max(improvement(task, r.lo, base), improvement(task, r.hi, base)),
                        "verdict_unadjusted": r.verdict})
    return pd.DataFrame(out)


def exploratory_table() -> pd.DataFrame:
    """Every stored paired comparison outside H1/H2, unadjusted, labelled exploratory."""
    pairs = pd.read_csv(TABLES / "midterm" / "us71_pairs.csv").dropna(subset=["delta"])
    keep = ~(((pairs.a == "B") & (pairs.b == "FT-base")) | ((pairs.a == "FT-base") & (pairs.b == "MT-GN15")))
    return pairs[keep].assign(family="exploratory (unadjusted)").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
def build_registry(ladder: pd.DataFrame, head: pd.DataFrame) -> list[dict]:
    reg = []
    for r in ladder.itertuples():
        reg.append({"key": f"ladder.{r.task}.{r.system}.test", "value": round(r.test, 3), "source": "results/tables/midterm/us71_systems.csv",
                    "where": {"task": r.task, "system": r.system}, "column": "test", "precision": 3})
        for col in ("lo", "hi"):
            reg.append({"key": f"ladder.{r.task}.{r.system}.{col}", "value": round(getattr(r, col), 3), "source": "results/final/tables/t1_ladder.csv",
                        "where": {"task": r.task, "system": r.system}, "column": col, "precision": 3})
    for r in head.itertuples():
        for col in ("delta", "lo", "hi", "p_raw", "p_holm", "improvement_pct"):
            reg.append({"key": f"{r.family}.{r.task}.{col}", "value": round(getattr(r, col), 3), "source": "results/final/tables/t2_headline.csv",
                        "where": {"family": r.family, "task": r.task}, "column": col, "precision": 3})
    return reg


def check_registry(reg: list[dict], root: Path = REPO) -> list[str]:
    """Re-read every source and compare at the stated precision; returns the list of mismatches (empty = all numbers resolve)."""
    bad, cache = [], {}
    for e in reg:
        path = root / e["source"]
        if "evidence" in e:                                              # number that only exists in prose: the exact sentence must still be in the doc
            if e["evidence"] not in path.read_text():
                bad.append(f"{e['key']}: sentence not found in {e['source']}: {e['evidence']!r}")
            continue
        if path not in cache:
            cache[path] = pd.read_csv(path)
        df = cache[path]
        mask = np.ones(len(df), bool)
        for k, v in e["where"].items():
            mask &= (df[k] == v).to_numpy()
        if mask.sum() != 1:
            bad.append(f"{e['key']}: {mask.sum()} rows match {e['where']} in {e['source']}")
            continue
        got = round(float(df.loc[mask, e["column"]].iloc[0]), e["precision"])
        if got != round(e["value"], e["precision"]):
            bad.append(f"{e['key']}: registry {e['value']} but {e['source']} has {got}")
    return bad


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"B": "#257de0", "F": "#f47230", "FT-base": "#00b894", "MT-GN15": "#f2a600", "MT-full": "#ee7fac"}   # fixed order, docs: dataviz reference palette, light
MARKER = {"B": "o", "F": "s", "FT-base": "D", "MT-GN15": "^", "MT-full": "P"}                                # shape = second encoding (grayscale, colour-blind readers)


def _style(plt):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
                         "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
                         "axes.facecolor": "white", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})


def fig_ladder(ladder: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig, axes = plt.subplots(3, 3, figsize=(11, 8.2))
    for ax, task in zip(axes.ravel(), R71.TASKS):
        d = ladder[ladder.task == task]
        ax.grid(axis="y", visible=False)
        for y, system in enumerate(LADDER):
            r = d[d.system == system]
            if r.empty:
                ax.text(0.5, 0.5, "", transform=ax.transAxes)
                continue
            r = r.iloc[0]
            ax.hlines(y, r.lo, r.hi, color=SERIES[system], lw=2, zorder=2, capstyle="round")
            ax.plot(r.test, y, MARKER[system], color=SERIES[system], mec="white", mew=1.2, ms=8, zorder=3)
        ax.set_yticks(range(len(LADDER)), LADDER)
        ax.set_ylim(len(LADDER) - 0.4, -0.6)
        key = d.metric.iloc[0]
        ax.set_title(f"{task}", loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("RMSE (lower is better)" if key == "rmse" else "macro-F1 (higher is better)", color=MUTED, fontsize=8)
        if task in ("l2_phone_error", "l2_word_error"):
            ax.text(0.5, LADDER.index("MT-GN15"), "no GradNorm run for L2", transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=8, color=MUTED)
    fig.suptitle("Test performance by system and task (point = test value, bar = 95% speaker-bootstrap interval)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def fig_forest(head: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    titles = {"H1": "H1  Fine-tuned (FT-base) vs baseline (B)", "H2": "H2  Multi-task (MT-GN15) vs single-task (FT-base)"}
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 8.0), gridspec_kw={"height_ratios": [9, 7]}, sharex=True)
    for ax, fam in zip(axes, ("H1", "H2")):
        d = head[head.family == fam].reset_index(drop=True)
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=MUTED, lw=1)
        for y, r in d.iterrows():
            sig = bool(r.holm_significant)
            ax.hlines(y, r.improvement_lo_pct, r.improvement_hi_pct, color=SERIES["B"], lw=2, capstyle="round")
            ax.plot(r.improvement_pct, y, "o", ms=8, mfc=SERIES["B"] if sig else "white", mec=SERIES["B"], mew=1.6, zorder=3)
        ax.set_yticks(range(len(d)), d.task)
        ax.set_ylim(len(d) - 0.4, -0.6)
        ax.set_title(titles[fam], loc="left", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("improvement of the second system over the first, % of the first system's value (right = better)", color=MUTED, fontsize=8)
    axes[0].annotate("filled = significant after Holm (alpha 0.05); hollow = not significant", (1.0, 1.03), xycoords="axes fraction", ha="right", fontsize=8, color=MUTED)
    fig.suptitle("Paired differences with 95% speaker-bootstrap intervals", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1] if __doc__ else None)
    ap.add_argument("--out", default=None, help="output directory (default results/final)")
    ap.add_argument("--no-fig", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else FINAL
    n_boot, seed = _bootstrap_cfg()

    ladder = ladder_table(n_boot, seed)
    head = headline_table(n_boot)
    explo = exploratory_table()
    tdir = out / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    ladder.to_csv(tdir / "t1_ladder.csv", index=False)
    head.to_csv(tdir / "t2_headline.csv", index=False)
    explo.to_csv(tdir / "t2_exploratory.csv", index=False)

    reg = build_registry(ladder, head)
    from src.evaluation import report_final_extra as EX
    extra_reg = EX.build_all(tdir, out, with_figures=not a.no_fig)
    reg += extra_reg
    from src.evaluation import report_external as EXT                       # US 11.1: PCC against published GOPT (t7_external*.csv, figure F8)
    reg += EXT.build_all(tdir, out, with_figures=not a.no_fig)
    from src.evaluation import report_sprint11 as S11                      # US 11.9: Sprint 11 tables T8-T9 and figures F9-F10 (needs results/tables/s11/us119_composite_own.csv)
    reg += S11.build_all(tdir, out, with_figures=not a.no_fig)
    if out == FINAL:
        bad = check_registry(reg)
        if bad:
            raise SystemExit("number registry does not resolve:\n  " + "\n  ".join(bad))
    (out / "numbers.json").write_text(json.dumps({"n_boot": n_boot, "seed": seed, "numbers": reg}, indent=1))
    if not a.no_fig:
        fig_ladder(ladder, out / "figures" / "f1_ladder")
        fig_forest(head, out / "figures" / "f2_forest")
    print(f"[report_final] wrote {len(ladder)} ladder rows, {len(head)} headline rows, {len(reg)} registry numbers -> {out}")


if __name__ == "__main__":
    main()
