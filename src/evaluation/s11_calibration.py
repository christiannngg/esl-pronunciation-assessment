"""Sprint 11 / US 11.3: post-hoc de-compression of the word- and phone-score heads (casebook case 7), selected on validation by a rule fixed in docs/sprint11_plan.md.

    python -m src.evaluation.s11_calibration select     # validation only  -> results/tables/s11/us113_selection.csv, us113_maps.json, us113_loso.csv
    python -m src.evaluation.s11_calibration test       # test, ONCE, only for the heads the rule adopted -> results/tables/s11/us113_calibration.csv

Inputs: results/analysis/s11/MT-GN15__<head>__val.npz (python -m src.evaluation.s11_val_predictions) and the US 7.1 test bundles results/analysis/us71/.

Candidate maps per head (fitted on the 19 validation speakers, truth on prediction):
    isotonic   monotone step map of the expert score on the prediction (stored as knots, applied with np.interp, so serving needs no scikit-learn)
    varmatch   affine map that gives the prediction the mean and the standard deviation of the expert scores
Rule (fixed before any run): a map is adopted for a head if, on validation, it reduces the absolute mean error in the lowest truth bin (word < 5,
phone < 1) by at least 30 % AND raises RMSE by no more than 5 % relative. If both qualify the lower validation RMSE wins; if neither does, nothing is adopted.

Declared test comparison (family H5, 2 heads, Holm): paired 500-sample speaker bootstrap (seed 0) of RMSE(calibrated) - RMSE(uncalibrated).
Slope, lowest-bin error and PCC are reported with their own speaker-bootstrap intervals and are not part of the family.
Diagnostic only, never used to select: leave-one-validation-speaker-out refits (the maps are fitted and scored on the same 19 speakers by the rule).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import metrics as M

REPO = Path(__file__).resolve().parents[2]
VAL_DIR = REPO / "results" / "analysis" / "s11"
TEST_DIR = REPO / "results" / "analysis" / "us71"
OUT = REPO / "results" / "tables" / "s11"
HEADS = {"word_accuracy": 5.0, "phone_score": 1.0}          # head -> upper edge of the "lowest truth bin" (y < edge)
BIAS_REDUCTION_MIN = 0.30
RMSE_RISE_MAX = 0.05
N_BOOT, SEED = 500, 0
MAPS = ("isotonic", "varmatch")


# --------------------------------------------------------------------------- #
# pure helpers (numpy only, unit-tested)
# --------------------------------------------------------------------------- #
def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2)))


def slope(y, p) -> float:
    """Slope of the prediction on the expert score (1 = no compression), the definition of report_us81."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    vy = y.var()
    return float("nan") if vy <= 1e-12 else float(np.mean((y - y.mean()) * (p - p.mean())) / vy)


def pcc(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.std() <= 1e-12 or p.std() <= 1e-12:
        return float("nan")
    return float(np.mean((y - y.mean()) * (p - p.mean())) / (y.std() * p.std()))


def low_bias(y, p, edge: float) -> float:
    """Mean (prediction - expert) over the rows with expert < edge; negative sign would mean under-prediction, so for compression it is positive."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = y < edge
    return float("nan") if not m.any() else float(np.mean(p[m] - y[m]))


def auroc_low(y, p, edge: float) -> float:
    """Probability that a randomly chosen expert-low row (y < edge) has a LOWER prediction than a randomly chosen other row. Invariant to any increasing map,
    so it measures what a calibration cannot change: whether the model ranks the low rows below the rest."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    low = y < edge
    n1, n0 = int(low.sum()), int((~low).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(-p).rank(method="average").to_numpy()
    return float((r[low].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_isotonic(pred, y) -> dict:
    """Isotonic regression of y on pred as knots; np.interp (clamped at both ends) reproduces its predictions."""
    from sklearn.isotonic import IsotonicRegression

    ir = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(np.asarray(pred, float), np.asarray(y, float))
    return {"kind": "isotonic", "x": [float(v) for v in ir.X_thresholds_], "y": [float(v) for v in ir.y_thresholds_]}


def fit_varmatch(pred, y) -> dict:
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    a = float(y.std() / pred.std())
    return {"kind": "varmatch", "a": a, "b": float(y.mean() - a * pred.mean())}


def apply_map(m: dict, pred) -> np.ndarray:
    pred = np.asarray(pred, float)
    if m["kind"] == "isotonic":
        return np.interp(pred, m["x"], m["y"])
    return m["a"] * pred + m["b"]


def fit_map(kind: str, pred, y) -> dict:
    return fit_isotonic(pred, y) if kind == "isotonic" else fit_varmatch(pred, y)


def stats(y, p, edge: float) -> dict:
    return {"rmse": rmse(y, p), "slope": slope(y, p), "pcc": pcc(y, p), "low_bias": low_bias(y, p, edge)}


def judge(before: dict, after: dict) -> dict:
    """The adoption rule on the validation numbers of one map."""
    b0 = abs(before["low_bias"])
    red = 0.0 if b0 < 1e-12 else 1.0 - abs(after["low_bias"]) / b0          # no bias to remove: nothing is reduced, the map cannot qualify
    rise = 0.0 if before["rmse"] < 1e-12 and after["rmse"] < 1e-12 else after["rmse"] / max(before["rmse"], 1e-12) - 1.0
    return {"bias_reduction": float(red), "rmse_rise": float(rise), "qualifies": bool(red >= BIAS_REDUCTION_MIN - 1e-9 and rise <= RMSE_RISE_MAX + 1e-9)}


def choose(rows: list[dict]) -> str | None:
    """rows: one dict per candidate with keys map, qualifies, val_rmse_after. Lower validation RMSE among the qualifying maps; None if none qualifies."""
    ok = [r for r in rows if r["qualifies"]]
    return min(ok, key=lambda r: (r["val_rmse_after"], r["map"]))["map"] if ok else None


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj, run = np.empty(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def loso_predictions(kind: str, pred, y, speaker) -> np.ndarray:
    """Out-of-fold mapped predictions: each speaker scored with the map fitted on the other speakers (diagnostic only)."""
    pred, y, speaker = np.asarray(pred, float), np.asarray(y, float), np.asarray(speaker)
    out = np.empty_like(pred)
    for s in np.unique(speaker):
        te = speaker == s
        out[te] = apply_map(fit_map(kind, pred[~te], y[~te]), pred[te])
    return out


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #
def load_val(head: str, d: Path = VAL_DIR) -> dict:
    b = np.load(d / f"MT-GN15__{head}__val.npz", allow_pickle=False)
    return {"y": b["y"].astype(float), "pred": b["pred"].astype(float), "speaker": b["speaker"].astype(str)}


def load_test(head: str, d: Path = TEST_DIR) -> dict:
    b = np.load(d / f"MT-GN15__{head}.npz", allow_pickle=False)
    return {"y": b["y"].astype(float), "pred": b["pred"].astype(float), "speaker": b["speaker"].astype(str)}


def cmd_select(out: Path, val_dir: Path) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    rows, maps, loso = [], {}, []
    for head, edge in HEADS.items():
        v = load_val(head, val_dir)
        before = stats(v["y"], v["pred"], edge)
        cand = []
        for kind in MAPS:
            m = fit_map(kind, v["pred"], v["y"])
            after = stats(v["y"], apply_map(m, v["pred"]), edge)
            j = judge(before, after)
            cand.append({"head": head, "map": kind, "n_val": len(v["y"]), "n_val_low": int((v["y"] < edge).sum()), "val_auroc_low": auroc_low(v["y"], v["pred"], edge), **{f"val_before_{k}": x for k, x in before.items()},
                         **{f"val_after_{k}": x for k, x in after.items()}, **j, "val_rmse_after": after["rmse"]})
            maps[(head, kind)] = m
            lo = stats(v["y"], loso_predictions(kind, v["pred"], v["y"], v["speaker"]), edge)
            loso.append({"head": head, "map": kind, **{f"loso_{k}": x for k, x in lo.items()}, "loso_bias_reduction": judge(before, lo)["bias_reduction"], "loso_rmse_rise": judge(before, lo)["rmse_rise"]})
        pick = choose(cand)
        for c in cand:
            c["adopted"] = c["map"] == pick
        rows += cand
    sel = pd.DataFrame(rows).drop(columns=["val_rmse_after"])
    sel.to_csv(out / "us113_selection.csv", index=False)
    pd.DataFrame(loso).to_csv(out / "us113_loso.csv", index=False)
    adopted = {h: next((c["map"] for c in rows if c["head"] == h and c["adopted"]), None) for h in HEADS}
    (out / "us113_maps.json").write_text(json.dumps({"adopted": adopted, "edges": HEADS, "rule": {"bias_reduction_min": BIAS_REDUCTION_MIN, "rmse_rise_max": RMSE_RISE_MAX},
                                                      "maps": {h: {k: maps[(h, k)] for k in MAPS} for h in HEADS}}, indent=1))
    return sel


def cmd_test(out: Path, test_dir: Path) -> pd.DataFrame:
    spec = json.loads((out / "us113_maps.json").read_text())
    rows, pvals = [], []
    for head, kind in spec["adopted"].items():
        if kind is None:
            rows.append({"head": head, "map": "none", "note": "no map met the rule on validation; test not evaluated"})
            continue
        edge = HEADS[head]
        t = load_test(head, test_dir)
        pa, pb = t["pred"], apply_map(spec["maps"][head][kind], t["pred"])

        def metric(y, p):
            return {"rmse": rmse(y, p), "slope": slope(y, p), "pcc": pcc(y, p), "low_bias": low_bias(y, p, edge)}

        ci_a = M.speaker_bootstrap(t["speaker"], t["y"], pa, metric, N_BOOT, SEED)
        ci_b = M.speaker_bootstrap(t["speaker"], t["y"], pb, metric, N_BOOT, SEED)
        pr = M.paired_speaker_bootstrap(t["speaker"], t["y"], pa, pb, lambda y, p: {"rmse": rmse(y, p)}, "rmse", n_boot=N_BOOT, seed=SEED)
        sa, sb = metric(t["y"], pa), metric(t["y"], pb)
        rows.append({"head": head, "map": kind, "n_test": len(t["y"]), "n_test_low": int((t["y"] < edge).sum()), "n_speakers": len(set(t["speaker"])),
                     **{f"before_{k}": v for k, v in sa.items()}, **{f"before_{k}_lo": ci_a[k][0] for k in sa}, **{f"before_{k}_hi": ci_a[k][1] for k in sa},
                     **{f"after_{k}": v for k, v in sb.items()}, **{f"after_{k}_lo": ci_b[k][0] for k in sb}, **{f"after_{k}_hi": ci_b[k][1] for k in sb},
                     "rmse_delta": pr["delta"], "rmse_delta_lo": pr["lo"], "rmse_delta_hi": pr["hi"], "p_raw": pr["p"], "family": "H5"})
        pvals.append((len(rows) - 1, pr["p"]))
    if pvals:
        # Holm over the family as DECLARED (2 heads): a head that was not adopted contributes p = 1
        full = [next((p for i, p in pvals if rows[i]["head"] == h), 1.0) for h in HEADS]
        adj = holm(full)
        for k, h in enumerate(HEADS):
            for i, _ in pvals:
                if rows[i]["head"] == h:
                    rows[i]["p_holm"] = float(adj[k])
                    rows[i]["holm_significant"] = bool(adj[k] < 0.05)
    df = pd.DataFrame(rows)
    df.to_csv(out / "us113_calibration.csv", index=False)
    return df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=["select", "test"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--val-dir", default=str(VAL_DIR))
    ap.add_argument("--test-dir", default=str(TEST_DIR))
    a = ap.parse_args(argv)
    pd.set_option("display.width", 220, "display.max_columns", 40)
    if a.cmd == "select":
        df = cmd_select(Path(a.out), Path(a.val_dir))
        print(df[["head", "map", "val_before_low_bias", "val_after_low_bias", "bias_reduction", "val_before_rmse", "val_after_rmse", "rmse_rise", "qualifies", "adopted"]].to_string(index=False))
    else:
        print(cmd_test(Path(a.out), Path(a.test_dir)).T.to_string())


if __name__ == "__main__":
    main()
