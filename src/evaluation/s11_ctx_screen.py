"""Sprint 11 / US 11.5: validation screen of the context-head variants against MT-GN15, by the rule fixed in docs/sprint11_plan.md BEFORE any variant was trained.

    python -m src.evaluation.s11_ctx_screen --variants ctx ctxgop            # reads experiments/results/multitask/<tag>/<head>/fold0/seed<s>.npz, writes
                                                                             # results/tables/s11/us115_val_screen.csv and us115_decision.json

Rule (validation only; the test split is never read here):
  * metric per head = the job's own validation error (RMSE for the six regression heads, 1 - macro-F1 for phone_mispron_t1.0); target heads also get validation PCC;
  * seeds: the seeds that exist for BOTH the variant and MT-GN15 (the 3-seed mean when all three ran); per-seed rows are written too;
  * ``--heads wp`` (post-hoc candidate `ctxgop_wp`, trained without the sentence heads that are served from MT-GN15 unchanged): the same rule over the three word / phone heads only;
  * a variant is ELIGIBLE if word_accuracy PCC or phone_score PCC rises by >= 0.01 over MT-GN15 AND no head's error is more than 2 % (relative) above MT-GN15's;
  * among eligible variants the larger summed PCC gain on the two target heads wins; if none is eligible there is no test run.
Tags: reference `mt63_gradnorm_a15` (MT-GN15, US 6.3); variants `s11_<variant>`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "experiments" / "results" / "multitask"
TABLES = REPO / "data" / "processed" / "features" / "tables"
OUT = REPO / "results" / "tables" / "s11"
REF_TAG = "mt63_gradnorm_a15"
HEADS = ["sent_accuracy", "sent_fluency", "sent_prosodic", "sent_total", "word_accuracy", "phone_score", "phone_mispron_t1.0"]
TARGETS = {"word_accuracy": ("so762_word", "y_word_accuracy"), "phone_score": ("so762_phone", "y_phone_score")}
WP_HEADS = ["word_accuracy", "phone_score", "phone_mispron_t1.0"]         # the post-hoc word / phone-only candidate (sentence heads stay MT-GN15)
PCC_GAIN, MAX_REL_WORSE = 0.01, 0.02


def pcc(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1])


def error_of(head: str, val_score: float) -> float:
    """RMSE for regression heads (val_score is the RMSE), 1 - macro-F1 for the classifier (val_score = -macro-F1)."""
    return float(1.0 + val_score) if head == "phone_mispron_t1.0" else float(val_score)


def load_seed(root: Path, tag: str, head: str, seed: int):
    f = root / tag / head / "fold0" / f"seed{seed}.npz"
    return np.load(f, allow_pickle=True) if f.exists() else None


def seeds_of(root: Path, tag: str, heads: list[str] | None = None) -> set[int]:
    out = None
    for h in heads or HEADS:
        s = {int(p.stem[4:]) for p in (root / tag / h / "fold0").glob("seed*.npz")}
        out = s if out is None else out & s
    return out or set()


def labels(table: str, col: str) -> np.ndarray:
    return pd.read_csv(TABLES / f"{table}_meta.csv.gz")[col].to_numpy(float)


def head_metrics(root: Path, tag: str, head: str, seed: int, y_all: dict) -> dict:
    d = load_seed(root, tag, head, seed)
    m = {"error": error_of(head, float(d["val_score"]))}
    if head in TARGETS:
        rows = d["val_rows"].astype(int)
        m["pcc"] = pcc(y_all[head][rows], d["val_pred"])
    return m


def screen(root: Path, ref_tag: str, variants: list[str], y_all: dict, heads: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (per-seed table, per variant x head table of means over the common seeds)."""
    per_seed, summ = [], []
    for v in variants:
        tag = f"s11_{v}"
        hs = heads or HEADS
        seeds = sorted(seeds_of(root, ref_tag, hs) & seeds_of(root, tag, hs))
        for h in hs:
            ref = [head_metrics(root, ref_tag, h, s, y_all) for s in seeds]
            var = [head_metrics(root, tag, h, s, y_all) for s in seeds]
            for s, r, x in zip(seeds, ref, var):
                per_seed.append({"variant": v, "head": h, "seed": s, **{f"ref_{k}": r[k] for k in r}, **{f"var_{k}": x[k] for k in x}})
            if not seeds:
                continue
            row = {"variant": v, "head": h, "n_seeds": len(seeds), "ref_error": np.mean([r["error"] for r in ref]), "var_error": np.mean([x["error"] for x in var])}
            row["error_rel_change"] = row["var_error"] / row["ref_error"] - 1.0
            if h in TARGETS:
                row["ref_pcc"], row["var_pcc"] = np.mean([r["pcc"] for r in ref]), np.mean([x["pcc"] for x in var])
                row["pcc_gain"] = row["var_pcc"] - row["ref_pcc"]
            summ.append(row)
    return pd.DataFrame(per_seed), pd.DataFrame(summ)


def decide(summary: pd.DataFrame, variants: list[str]) -> dict:
    out = {"rule": {"pcc_gain": PCC_GAIN, "max_rel_worse": MAX_REL_WORSE}, "variants": {}}
    best, best_gain = None, -np.inf
    for v in variants:
        s = summary[summary.variant == v]
        if s.empty:
            out["variants"][v] = {"status": "missing"}
            continue
        t = s[s["head"].isin(TARGETS)].set_index("head")
        gains = {h: float(t.loc[h, "pcc_gain"]) for h in TARGETS}
        worse = {h: float(r.error_rel_change) for h, r in s.set_index("head").iterrows() if r.error_rel_change > MAX_REL_WORSE}
        helps = [h for h, g in gains.items() if g >= PCC_GAIN - 1e-12]
        eligible = bool(helps) and not worse
        total = sum(gains.values())
        out["variants"][v] = {"eligible": eligible, "pcc_gain": gains, "summed_gain": total, "heads_that_pass_gain": helps, "heads_worse_than_2pct": worse, "n_seeds": int(s.n_seeds.iloc[0])}
        if eligible and total > best_gain:
            best, best_gain = v, total
    out["selected"] = best
    out["test_run"] = best is not None
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["ctx", "ctxgop"])
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--ref-tag", default=REF_TAG)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--stem", default="us115")
    ap.add_argument("--heads", choices=["all", "wp"], default="all", help="wp = only the word / phone heads (post-hoc candidate trained without sentence heads)")
    a = ap.parse_args(argv)
    y_all = {h: labels(*TARGETS[h]) for h in TARGETS}
    per_seed, summ = screen(Path(a.root), a.ref_tag, a.variants, y_all, WP_HEADS if a.heads == "wp" else None)
    dec = decide(summ, a.variants)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(out / f"{a.stem}_val_screen_per_seed.csv", index=False)
    summ.to_csv(out / f"{a.stem}_val_screen.csv", index=False)
    (out / f"{a.stem}_decision.json").write_text(json.dumps(dec, indent=2, default=float))
    pd.set_option("display.width", 200)
    print(summ.round(4).to_string(index=False))
    print(json.dumps(dec, indent=2, default=float))


if __name__ == "__main__":
    main()
