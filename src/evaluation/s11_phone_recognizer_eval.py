"""Sprint 11 / US 11.4, Evaluation A: mispronunciation detection on SpeechOcean762, with and without the phoneme-recognizer channel.

    python -m src.evaluation.s11_phone_recognizer_eval select --model lv60    # validation only: leave-one-speaker-out macro-F1 of four systems, and the fusion adoption decision
    python -m src.evaluation.s11_phone_recognizer_eval test   --model lv60    # the one test evaluation (refuses a second run without --force)

Systems, all scored on the same phones (`phone_mispron_t1.0`; positive = expert phone score below 1):
    mt        MT-GN15 seed-0 error probability (the served model), one threshold chosen on validation
    mismatch  the recognizer did not hear the canonical phone (substitution or deletion); a 0/1 decision, no threshold
    gop       -gop_mean (low goodness of pronunciation = likely error), one threshold chosen on validation
    fusion    logistic regression on [logit(mt probability), gop_mean, mismatch] fitted on validation speakers only
Rules fixed before any number was computed (plan, US 11.4):
    * Every threshold maximises macro-F1 (mean of the F1 of the error class and the correct class) on the speakers it is chosen on; candidates = 200 quantiles of the score from 0.5 to 0.999.
    * Validation comparison is leave-one-speaker-out (19 folds): the logistic regression and the threshold are refit on 18 speakers and applied to the 19th, for fusion and
      for the two thresholded single systems alike, so no system is judged on speakers it was tuned on.
    * Fusion is adopted if its leave-one-speaker-out validation macro-F1 exceeds that of `mt` by at least 0.01. Adopted or not, the test interval is reported (H6, one comparison, so no Holm step).
    * The fusion model and the thresholds used on test are fitted once on all 19 validation speakers. `gop_max` and the 0.5 default threshold appear as sensitivity rows only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.evaluation import metrics as M

REPO = Path(__file__).resolve().parents[2]
AN = REPO / "results" / "analysis" / "s11"
RUN = AN / "us114"
OUT = REPO / "results" / "tables" / "s11"
TASK = "phone_mispron_t1.0"
N_BOOT, SEED = 500, 0
MARGIN = 0.01
QUANTILES = np.linspace(0.5, 0.999, 200)
CLF = M.fast_clf_factory(2, positive=1)


# --------------------------------------------------------------------------- #
# pure helpers
# --------------------------------------------------------------------------- #
def macro_f1(y, flag) -> float:
    return CLF(np.asarray(y, int), np.asarray(flag, int))["macro_f1"]


def auroc(y, score) -> float:
    y, s = np.asarray(y, int), np.asarray(score, float)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        raise ValueError("one class only")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def best_threshold(y, score, quantiles=QUANTILES) -> float:
    """Threshold t (flag = score > t) with the largest macro-F1; ties go to the smaller t."""
    y, s = np.asarray(y, int), np.asarray(score, float)
    cand = np.unique(np.quantile(s, quantiles))
    f = [macro_f1(y, s > t) for t in cand]
    return float(cand[int(np.argmax(f))])


def logit(p, eps: float = 1e-4):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def features(df: pd.DataFrame, gop_fill: float | None = None, gop_col: str = "gop_mean") -> tuple[np.ndarray, float]:
    """[logit(prob), gop, mismatch]; a missing GOP is filled with ``gop_fill`` (the training median when None)."""
    g = df[gop_col].to_numpy(float)
    fill = float(np.nanmedian(g)) if gop_fill is None else gop_fill
    g = np.where(np.isnan(g), fill, g)
    return np.column_stack([logit(df["prob"]), g, df["mismatch"].to_numpy(float)]), fill


class Fusion:
    """Standardise, then logistic regression (C = 1); the threshold is the macro-F1 maximiser on the training rows."""

    def __init__(self, gop_col: str = "gop_mean"):
        self.gop_col = gop_col

    def fit(self, df: pd.DataFrame) -> "Fusion":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        X, self.fill = features(df, None, self.gop_col)
        self.scaler = StandardScaler().fit(X)
        self.lr = LogisticRegression(C=1.0, max_iter=1000).fit(self.scaler.transform(X), df["y"].to_numpy(int))
        self.threshold = best_threshold(df["y"], self.score(df))
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        X, _ = features(df, self.fill if hasattr(self, "fill") else None, self.gop_col)
        return self.lr.predict_proba(self.scaler.transform(X))[:, 1]

    def flag(self, df: pd.DataFrame) -> np.ndarray:
        return self.score(df) > self.threshold


def fusion_dict(fu: "Fusion") -> dict:
    """The fitted fusion as plain numbers (what `us114_A_decision.json` stores and `phone_recognizer.fusion_from_decision` applies)."""
    return {"features": ["logit(prob)", "gop_mean", "mismatch"], "coef": fu.lr.coef_[0].tolist(), "intercept": float(fu.lr.intercept_[0]),
            "scaler_mean": fu.scaler.mean_.tolist(), "scaler_scale": fu.scaler.scale_.tolist(), "gop_fill": fu.fill, "threshold": fu.threshold}


def single_scores(df: pd.DataFrame) -> dict:
    """The score each thresholded single system uses (higher = more likely an error)."""
    return {"mt": df["prob"].to_numpy(float), "gop": -np.nan_to_num(df["gop_mean"].to_numpy(float), nan=float(np.nanmedian(df["gop_mean"]))),
            "gop_max": -np.nan_to_num(df["gop_max"].to_numpy(float), nan=float(np.nanmedian(df["gop_max"])))}


def loso_flags(df: pd.DataFrame) -> dict:
    """Leave-one-speaker-out decisions of every system: {system: (flags, scores)} in the row order of ``df``."""
    spk = df["speaker"].to_numpy()
    n = len(df)
    flags = {k: np.zeros(n, bool) for k in ("mt", "gop", "gop_max", "fusion", "mismatch")}
    scores = {k: np.zeros(n) for k in ("mt", "gop", "gop_max", "fusion")}
    S = single_scores(df)
    y = df["y"].to_numpy(int)
    flags["mismatch"] = df["mismatch"].to_numpy(bool)
    for s in np.unique(spk):
        te, tr = spk == s, spk != s
        for k in ("mt", "gop", "gop_max"):
            t = best_threshold(y[tr], S[k][tr])
            flags[k][te] = S[k][te] > t
            scores[k][te] = S[k][te]
        fu = Fusion().fit(df[tr])
        flags["fusion"][te] = fu.flag(df[te])
        scores["fusion"][te] = fu.score(df[te])
    return {"flags": flags, "scores": scores}


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #
def load_joined(model: str, split: str, an: Path = AN, run: Path = RUN) -> pd.DataFrame:
    """Recognizer rows joined to the MT-GN15 seed-0 predictions of the same phones (row order of the npz)."""
    from src.models import frozen_heads as FH
    from src.models.baselines import build_tasks, load_config
    b = np.load(an / f"MT-GN15__{TASK}__{split}_seed0.npz", allow_pickle=False)
    _, meta = FH.load_labels(build_tasks(load_config())[TASK])
    m = meta.iloc[np.asarray(b["rows"])][["utt_id", "word_idx", "phone_idx", "speaker"]].reset_index(drop=True)
    m["utt_id"] = m["utt_id"].map(lambda x: str(int(x)))
    m["y"], m["prob"] = np.asarray(b["y"], int), np.asarray(b["prob"], float)
    assert (m["speaker"].to_numpy() == np.asarray(b["speaker"])).all(), "speaker order differs from the bundle"
    r = pd.read_csv(run / f"{model}__so762_{split}__phones.csv.gz", dtype={"utt_id": str}).drop(columns=["speaker"])
    d = m.merge(r, on=["utt_id", "word_idx", "phone_idx"], how="left", validate="one_to_one")
    miss = int(d["outcome"].isna().sum())
    assert miss == 0, f"{miss} of {len(d)} phones have no recognizer row (run the whole split, not --limit)"
    d["mismatch"] = d["outcome"].isin(["substitution", "deletion"]).astype(int)
    return d


def _ci_row(df, y, name, flag, score, n_boot=N_BOOT):
    spk = df["speaker"].to_numpy()
    f = CLF(y, flag.astype(int))
    row = {"system": name, "macro_f1": f["macro_f1"], "f1_error": f["f1"], "precision": f["precision"], "recall": f["recall"], "flagged_pct": 100 * float(flag.mean())}
    ci = M.speaker_bootstrap(spk, y, flag.astype(int), CLF, n_boot, SEED)
    for k in ("macro_f1", "precision", "recall"):
        row[f"{k}_lo"], row[f"{k}_hi"] = ci[k]
    if score is not None:
        row["auroc"] = auroc(y, score)
        a = M.speaker_bootstrap(spk, y, score, lambda yy, ss: {"auroc": auroc(yy, ss)}, n_boot, SEED)
        row["auroc_lo"], row["auroc_hi"] = a["auroc"]
    return row


def cmd_select(model: str, out: Path = OUT, an: Path = AN, run: Path = RUN) -> dict:
    d = load_joined(model, "val", an, run)
    y = d["y"].to_numpy(int)
    L = loso_flags(d)
    rows = []
    for k in ("mt", "mismatch", "gop", "fusion", "gop_max"):
        sc = L["scores"].get(k)
        rows.append({"system": k, "loso_macro_f1": macro_f1(y, L["flags"][k]), "auroc": auroc(y, sc) if sc is not None else float("nan")})
    sel = pd.DataFrame(rows)
    gain = float(sel.set_index("system").loc["fusion", "loso_macro_f1"] - sel.set_index("system").loc["mt", "loso_macro_f1"])
    out.mkdir(parents=True, exist_ok=True)
    sel.to_csv(out / "us114_A_selection.csv", index=False)
    fu = Fusion().fit(d)
    S = single_scores(d)
    dec = {"model": model, "n_phones": int(len(d)), "n_errors": int(y.sum()), "n_speakers": int(d["speaker"].nunique()),
           "fusion_gain_loso_macro_f1": gain, "margin": MARGIN, "adopt_fusion": bool(gain >= MARGIN - 1e-9),
           "fusion": fusion_dict(fu),
           "thresholds": {k: best_threshold(y, S[k]) for k in ("mt", "gop", "gop_max")},
           "gop_missing": int(d["gop_mean"].isna().sum())}
    (out / "us114_A_decision.json").write_text(json.dumps(dec, indent=1))
    print(sel.to_string(index=False))
    print(f"[us114-A] fusion gain {gain:+.4f} (margin {MARGIN}) -> adopt = {dec['adopt_fusion']}")
    return dec


def cmd_test(model: str, out: Path = OUT, an: Path = AN, run: Path = RUN, force: bool = False) -> pd.DataFrame:
    dst = out / "us114_A_test.csv"
    if dst.exists() and not force:
        raise SystemExit(f"{dst} exists: the test set is evaluated once per system. Delete the file deliberately (or pass --force) to repeat.")
    dec = json.loads((out / "us114_A_decision.json").read_text())
    val, test = load_joined(model, "val", an, run), load_joined(model, "test", an, run)
    y = test["y"].to_numpy(int)
    fu = Fusion().fit(val)
    St = single_scores(test)
    flags = {"mt": St["mt"] > dec["thresholds"]["mt"], "mismatch": test["mismatch"].to_numpy(bool), "gop": St["gop"] > dec["thresholds"]["gop"],
             "fusion": fu.flag(test), "gop_max": St["gop_max"] > dec["thresholds"]["gop_max"]}
    scores = {"mt": St["mt"], "gop": St["gop"], "fusion": fu.score(test), "gop_max": St["gop_max"], "mismatch": test["mismatch"].to_numpy(float)}
    rows = [_ci_row(test, y, k, flags[k], scores[k]) | {"adopted": bool(dec["adopt_fusion"]) if k == "fusion" else None} for k in ("mt", "mismatch", "gop", "fusion", "gop_max")]
    h6 = M.paired_speaker_bootstrap(test["speaker"].to_numpy(), y, flags["mt"].astype(int), flags["fusion"].astype(int), CLF, "macro_f1", n_boot=N_BOOT, seed=SEED)
    df = pd.DataFrame(rows)
    df["h6_delta_macro_f1"] = np.where(df["system"] == "fusion", h6["delta"], np.nan)
    df["h6_lo"] = np.where(df["system"] == "fusion", h6["lo"], np.nan)
    df["h6_hi"] = np.where(df["system"] == "fusion", h6["hi"], np.nan)
    df["h6_p"] = np.where(df["system"] == "fusion", h6["p"], np.nan)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)
    print(df[["system", "macro_f1", "macro_f1_lo", "macro_f1_hi", "precision", "recall", "auroc"]].to_string(index=False))
    print(f"[us114-A] H6 fusion - MT-GN15 macro-F1: {h6['delta']:+.4f} [{h6['lo']:+.4f}, {h6['hi']:+.4f}], p = {h6['p']:.4f}")
    return df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "test"])
    ap.add_argument("--model", default="lv60")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cmd_select(a.model) if a.cmd == "select" else cmd_test(a.model, force=a.force)


if __name__ == "__main__":
    main()
