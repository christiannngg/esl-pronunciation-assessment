"""US 11.7: fit the traditional-feature baseline (B) once more on the SO762 training speakers and save it for the demo.

    python -m src.models.baseline_serving_fit                     # writes results/models/baseline/b_serving.joblib
    python -m src.models.baseline_serving_fit --phone-score ridge # smaller bundle: ridge instead of the selected random forest for the phone score

Nothing is re-selected: every model uses the family and hyper-parameter US 3.1 chose on validation, and the feature set the US 3.3 headline used
(MFCC + pitch / energy / pause for sentence and word, MFCC only for phone). The training rows are the Sprint 2 training speakers, as in the reported B.
    sentence  4 x random forest  (min_samples_leaf per target from us31_selected.csv)   MFCC + prosody
    word      random forest      word_accuracy                                           MFCC + prosody
    phone     random forest      phone_score                                              MFCC
    flag      logistic regression, balanced class weights (US 3.3 `cw`), phone score < 1.0 is the positive class, flagged above 0.5   MFCC
The "+thr" decision weights of the US 3.3 headline are NOT used here: the demo flags at 0.5 (stated in docs/us91_backend.md).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.models import baselines as BL
from src.serving.baseline import DEFAULT_BUNDLE

REPO = Path(__file__).resolve().parents[2]
PHONE_THRESHOLD = 0.5


def selected(task: str, model: str) -> dict:
    sel = pd.read_csv(REPO / "results" / "tables" / "baseline" / "us31_selected.csv")
    config = sel[(sel.task == task) & (sel.model == model)]["config"].iloc[0]
    key = next(k for k in ("alpha", "C", "min_samples_leaf") if config.startswith(k))
    v = config[len(key):]
    return {key: float(v) if "." in v else int(v)}


def fit_one(cfg: dict, tasks: dict, name: str, model: str, extra: str | None, class_weight=None):
    task = tasks[name]
    spec = {"extra": extra} if extra else {}
    X, y, meta, _ = BL.load_task(task, spec)
    tr = (meta["split"] == "train").to_numpy()
    est = BL.build_model(task, model, selected(name, model), cfg, class_weight)
    t0 = time.time()
    est.fit(X[tr], y[tr])
    print(f"[b-serving] {name:<20} {model:<7} rows={int(tr.sum()):>6} cols={X.shape[1]:>4} fit {time.time() - t0:6.1f}s", flush=True)
    return est, X.shape[1]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--phone-score", choices=["rf", "ridge"], default="rf")
    a = ap.parse_args(argv)
    import joblib
    cfg = BL.load_config()
    tasks = BL.build_tasks(cfg)
    n_features, sentence = {}, {}
    for h in ("sent_accuracy", "sent_fluency", "sent_prosodic", "sent_total"):
        sentence[h], n_features["sentence"] = fit_one(cfg, tasks, h, "rf", "pros")
    word, n_features["word"] = fit_one(cfg, tasks, "word_accuracy", "rf", "pros")
    phone_score, n_features["phone"] = fit_one(cfg, tasks, "phone_score", a.phone_score, None)
    flag, _ = fit_one(cfg, tasks, "phone_mispron_t1.0", "logreg", None, class_weight="balanced")
    bundle = {"label": "traditional features (MFCC + prosody)", "sentence": sentence, "word": word, "phone_score": phone_score,
              "phone_mispron": flag, "phone_threshold": PHONE_THRESHOLD, "n_features": n_features,
              "phone_score_model": a.phone_score, "fitted": time.strftime("%Y-%m-%d")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, a.out, compress=3)
    print(f"[b-serving] wrote {a.out} ({a.out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
