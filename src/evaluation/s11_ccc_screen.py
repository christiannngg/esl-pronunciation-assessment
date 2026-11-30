"""Sprint 11 / US 11.6: validation screen of the CCC-loss variants against their matched references, by the rule fixed in docs/sprint11_plan.md before training.

    python -m src.evaluation.s11_ccc_screen            # reads experiments/results/multitask, writes results/tables/s11/us116_val_screen.csv, us116_decision.json

Candidates and their matched references (same architecture and seeds, only the CCC term differs):
    ccc            vs  mt63_gradnorm_a15 (MT-GN15, seven heads)
    ctxgop_wp_ccc  vs  s11_ctxgop_wp     (the US 11.5 post-hoc composite recipe)
Rule (validation only): ELIGIBLE if the slope of the prediction on the expert score (cov(y, p) / var(y), 1 = no compression) rises by >= 0.05 on BOTH target heads
(word_accuracy, phone_score) and the validation RMSE of each rises by no more than 3 % (relative). If both candidates are eligible, the larger summed slope gain wins.
PCC and the error change of the other heads are reported, never used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import s11_ctx_screen as S

OUT = S.OUT
CANDIDATES = {"ccc": ("mt63_gradnorm_a15", S.HEADS), "ctxgop_wp_ccc": ("s11_ctxgop_wp", S.WP_HEADS)}
SLOPE_GAIN, MAX_RMSE_REL = 0.05, 0.03


def slope(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((y - y.mean()) * (p - p.mean())) / y.var())


def seed_metrics(root: Path, tag: str, head: str, seed: int, y_all: dict) -> dict:
    d = S.load_seed(root, tag, head, seed)
    out = {"error": S.error_of(head, float(d["val_score"]))}
    if head in S.TARGETS:
        rows = d["val_rows"].astype(int)
        y, p = y_all[head][rows], d["val_pred"]
        out.update({"slope": slope(y, p), "pcc": S.pcc(y, p)})
    return out


def screen(root: Path, y_all: dict, candidates: dict | None = None) -> pd.DataFrame:
    rows = []
    for v, (ref_tag, heads) in (candidates or CANDIDATES).items():
        tag = f"s11_{v}"
        seeds = sorted(S.seeds_of(root, ref_tag, heads) & S.seeds_of(root, tag, heads))
        for h in heads:
            if not seeds:
                continue
            a = [seed_metrics(root, ref_tag, h, s, y_all) for s in seeds]
            b = [seed_metrics(root, tag, h, s, y_all) for s in seeds]
            r = {"variant": v, "reference": ref_tag, "head": h, "n_seeds": len(seeds), "ref_error": np.mean([x["error"] for x in a]), "var_error": np.mean([x["error"] for x in b])}
            r["error_rel_change"] = r["var_error"] / r["ref_error"] - 1.0
            if h in S.TARGETS:
                for k in ("slope", "pcc"):
                    r[f"ref_{k}"], r[f"var_{k}"] = np.mean([x[k] for x in a]), np.mean([x[k] for x in b])
                    r[f"{k}_gain"] = r[f"var_{k}"] - r[f"ref_{k}"]
            rows.append(r)
    return pd.DataFrame(rows)


def decide(df: pd.DataFrame, candidates: dict | None = None) -> dict:
    out = {"rule": {"slope_gain": SLOPE_GAIN, "max_rmse_rel": MAX_RMSE_REL}, "variants": {}}
    best, best_gain = None, -np.inf
    for v in (candidates or CANDIDATES):
        s = df[(df.variant == v) & df["head"].isin(S.TARGETS)] if len(df) else df
        if len(s) != len(S.TARGETS):
            out["variants"][v] = {"status": "missing"}
            continue
        s = s.set_index("head")
        gains = {h: float(s.loc[h, "slope_gain"]) for h in S.TARGETS}
        worse = {h: float(s.loc[h, "error_rel_change"]) for h in S.TARGETS if s.loc[h, "error_rel_change"] > MAX_RMSE_REL}
        ok = all(g >= SLOPE_GAIN - 1e-12 for g in gains.values()) and not worse
        total = sum(gains.values())
        out["variants"][v] = {"eligible": bool(ok), "slope_gain": gains, "summed_gain": total, "heads_rmse_worse_than_3pct": worse, "n_seeds": int(s["n_seeds"].iloc[0])}
        if ok and total > best_gain:
            best, best_gain = v, total
    out["selected"], out["test_run"] = best, best is not None
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(S.ROOT))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    y_all = {h: S.labels(*S.TARGETS[h]) for h in S.TARGETS}
    df = screen(Path(a.root), y_all)
    dec = decide(df)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "us116_val_screen.csv", index=False)
    (out / "us116_decision.json").write_text(json.dumps(dec, indent=2, default=float))
    pd.set_option("display.width", 220)
    print(df.round(4).to_string(index=False))
    print(json.dumps(dec, indent=2, default=float))


if __name__ == "__main__":
    main()
