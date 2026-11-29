"""Sprint 11 / US 11.4, Evaluation B: zero-shot error types on L2-ARCTIC from the phoneme recognizer.

    python -m src.evaluation.s11_phone_recognizer_l2 run [--model lv60] [--device cuda] [--limit N]   # recognizer over the 3,599 annotated utterances (needs torch; lab GPU or Mac)
    python -m src.evaluation.s11_phone_recognizer_l2 score                                          # pandas only: align, classify every annotated unit, macro-F1 with speaker bootstrap

Rules fixed before the run (plan, US 11.4, Evaluation B):
  * Units = exactly the rows of the existing `l2_phone` task (`l2_phone_meta.csv.gz`: corpus `arctic`, silence excluded; 120,243 units, 3,599 utterances, 24 speakers). Labels = its `error_class`
    (correct, substitution, deletion, addition). Each speaker is a test speaker in exactly one of the four folds, so one pass over all units scores every fold's test speakers once; nothing is trained or tuned.
  * Canonical sequence of an utterance = the `cpl_base` of its non-addition units, in order (stress removed, ARPAbet base labels). The recognizer sees only the audio; no annotation boundary is used.
  * Prediction per unit from the Levenshtein alignment of the recognized phones to that sequence (`phone_recognizer.align`, the Evaluation A rules):
      slot unit: match -> correct, substitution -> substitution, deletion -> deletion;
      addition unit: it sits in the gap before canonical slot k (k = number of slot units before it); with n_ins the number of recognizer insertions in that gap, the j-th (from 0) addition unit of that gap
      is predicted `addition` if n_ins > j, else `correct`.
  * Metrics: pooled 4-class macro-F1 over all units (the headline), per-class precision / recall / F1, the mean of the four folds' macro-F1, and a speaker-level bootstrap interval (500 draws, seed 0) for the
    pooled value. Reported next to the existing ladder (B 0.403, F 0.523, FT-base 0.559, FT-stab 0.576, MT-full 0.577), with the difference in protocol stated: the trained models see the annotated unit
    boundaries (a unit is given, only its class is predicted), the recognizer does not and must find the errors from the audio and the canonical text.
  * Descriptive extras, no selection: recognizer insertions in gaps with no annotated addition unit (unscored false alarms); among true substitutions predicted substitution, the share whose heard phone equals
    the annotators' perceived phone.
Output: results/analysis/s11/us114/lv60__l2arctic__heard.csv.gz; results/tables/s11/us114_B_{units.csv.gz,summary.csv,decision.json}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import phone_recognizer as PR

REPO = Path(__file__).resolve().parents[2]
RAW_OUT = REPO / "results" / "analysis" / "s11" / "us114"
OUT = REPO / "results" / "tables" / "s11"
META = REPO / "data" / "processed" / "features" / "tables" / "l2_phone_meta.csv.gz"
CLEAN = REPO / "data" / "processed" / "alignments" / "l2arctic_phones_clean.csv.gz"
AUDIO = REPO / "data" / "processed" / "audio" / "l2arctic"
CLASSES = ["correct", "substitution", "deletion", "addition"]
LADDER = {"B": 0.403, "F": 0.523, "FT-base": 0.559, "FT-stab": 0.576, "MT-full": 0.577}


def load_units(meta_path: Path = META, clean_path: Path = CLEAN) -> pd.DataFrame:
    """The l2_phone task's units, with the canonical / perceived base phones from the cleaned annotation."""
    m = pd.read_csv(meta_path)
    c = pd.read_csv(clean_path, usecols=["utt_id", "phone_idx", "cpl_base", "ppl_base"])
    u = m.merge(c, on=["utt_id", "phone_idx"], how="left", validate="one_to_one")
    return u.sort_values(["utt_id", "phone_idx"]).reset_index(drop=True)


def predict_utterance(classes: list[str], canon: list[str], heard: list[str]) -> dict:
    """Predicted class per unit (same order as ``classes``) plus the heard phone of each slot unit and the number of recognizer insertions in gaps with no addition unit."""
    al = PR.align(heard, canon)
    pred, heard_phone, k, seen = [], [], 0, {}
    for cls in classes:
        if cls == "addition":
            j = seen.get(k, 0)
            seen[k] = j + 1
            pred.append("addition" if al["insertions"][k] > j else "correct")
            heard_phone.append(None)
        else:
            o = al["outcome"][k]
            pred.append({"match": "correct", "substitution": "substitution", "deletion": "deletion"}[o])
            heard_phone.append(al["heard"][k])
            k += 1
    unscored = int(sum(n for g, n in enumerate(al["insertions"]) if n and seen.get(g, 0) == 0))
    return {"pred": pred, "heard": heard_phone, "unscored_insertions": unscored}


def confusion(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    idx = {c: i for i, c in enumerate(CLASSES)}
    cm = np.zeros((4, 4), dtype=np.int64)
    np.add.at(cm, ([idx[a] for a in y], [idx[a] for a in p]), 1)
    return cm


def macro_f1_cm(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(4), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(4), where=cm.sum(1) > 0)
    f = np.divide(2 * prec * rec, prec + rec, out=np.zeros(4), where=(prec + rec) > 0)
    return float(f.mean())


def per_class(cm: np.ndarray) -> pd.DataFrame:
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.full(4, np.nan), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.full(4, np.nan), where=cm.sum(1) > 0)
    f = 2 * prec * rec / (prec + rec)
    return pd.DataFrame({"class": CLASSES, "support": cm.sum(1), "predicted": cm.sum(0), "precision": prec, "recall": rec, "f1": f})


def speaker_bootstrap(units: pd.DataFrame, n_boot: int = 500, seed: int = 0) -> tuple[float, float]:
    spk = sorted(units.speaker.unique())
    cms = {s: confusion(g.error_class.to_numpy(), g.pred.to_numpy()) for s, g in units.groupby("speaker")}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(spk), len(spk), replace=True)
        vals.append(macro_f1_cm(sum(cms[spk[i]] for i in pick)))
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def score(units: pd.DataFrame, heard_by_utt: dict[str, list[str]]) -> tuple[pd.DataFrame, int]:
    """Adds `pred` and `heard_phone` columns to the units; returns them and the number of unscored recognizer insertions."""
    out, unscored = [], 0
    for utt, g in units.groupby("utt_id", sort=False):
        g = g.sort_values("phone_idx")
        canon = [PR.canon_base(p) for p, c in zip(g.cpl_base, g.error_class) if c != "addition"]
        r = predict_utterance(g.error_class.tolist(), canon, heard_by_utt[utt])
        unscored += r["unscored_insertions"]
        out.append(g.assign(pred=r["pred"], heard_phone=r["heard"]))
    return pd.concat(out, ignore_index=True), unscored


def summarize(u: pd.DataFrame, unscored: int) -> tuple[pd.DataFrame, dict]:
    cm = confusion(u.error_class.to_numpy(), u.pred.to_numpy())
    lo, hi = speaker_bootstrap(u)
    folds = [macro_f1_cm(confusion(g.error_class.to_numpy(), g.pred.to_numpy())) for _, g in u.groupby("fold")]
    sub = u[(u.error_class == "substitution") & (u.pred == "substitution")]
    same = float((sub.heard_phone.map(PR.canon_base) == sub.ppl_base.map(lambda x: PR.canon_base(x) if isinstance(x, str) else None)).mean()) if len(sub) else float("nan")
    dec = {"macro_f1_pooled": macro_f1_cm(cm), "lo": lo, "hi": hi, "macro_f1_fold_mean": float(np.mean(folds)), "macro_f1_by_fold": folds, "units": int(len(u)),
           "speakers": int(u.speaker.nunique()), "unscored_recognizer_insertions": unscored, "true_sub_predicted_sub": int(len(sub)), "heard_equals_perceived_share": same, "ladder": LADDER,
           "confusion_rows_true_cols_pred": cm.tolist(), "classes": CLASSES}
    return per_class(cm), dec


def cmd_run(model: str, device: str | None, limit: int | None) -> None:
    import soundfile as sf
    import torch

    from src.evaluation import s11_phone_recognizer_run as RUN

    units = load_units()
    utts = units[["utt_id", "speaker"]].drop_duplicates().reset_index(drop=True)
    if limit:
        utts = utts.head(limit)
    fe, rec, device = RUN.load_recognizer(model, device)
    _, id2tok, blank = RUN.load_vocab(model)
    rows = []
    for n, r in enumerate(utts.itertuples(), 1):
        wav, sr = sf.read(str(AUDIO / r.speaker / f"{r.utt_id}.wav"), dtype="float32")
        assert sr == 16000, f"{r.utt_id}: {sr} Hz"
        wav = wav.mean(axis=1) if wav.ndim > 1 else wav
        with torch.no_grad():
            logits = rec(fe(wav, sampling_rate=16000, return_tensors="pt").input_values.to(device)).logits[0].float()
        heard, n_unk = PR.tokens_to_arpabet(PR.decode_ctc(logits.argmax(-1).cpu().numpy(), id2tok, blank))
        rows.append({"utt_id": r.utt_id, "heard": " ".join(heard), "n_unk": n_unk})
        if n % 200 == 0:
            print(f"[us114-B] {n}/{len(utts)} utterances", flush=True)
    RAW_OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RAW_OUT / f"{model}__l2arctic__heard.csv.gz", index=False)
    print(f"[us114-B] wrote {len(rows)} utterances on {device}")


def cmd_score(model: str) -> None:
    units = load_units()
    h = pd.read_csv(RAW_OUT / f"{model}__l2arctic__heard.csv.gz", keep_default_na=False)
    heard = {u: s.split() for u, s in zip(h.utt_id, h.heard)}
    units = units[units.utt_id.isin(heard)]
    u, unscored = score(units, heard)
    pc, dec = summarize(u, unscored)
    OUT.mkdir(parents=True, exist_ok=True)
    u.drop(columns=["gender", "ann_dur", "is_deviation", "is_err"], errors="ignore").to_csv(OUT / "us114_B_units.csv.gz", index=False)
    pc.to_csv(OUT / "us114_B_summary.csv", index=False)
    (OUT / "us114_B_decision.json").write_text(json.dumps(dec, indent=1))
    print(pc.to_string(index=False))
    print(json.dumps({k: v for k, v in dec.items() if k != "confusion_rows_true_cols_pred"}, indent=1))
    print("confusion (rows true, cols predicted):", dec["classes"])
    print(np.array(dec["confusion_rows_true_cols_pred"]))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "score"])
    ap.add_argument("--model", default="lv60")
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    cmd_run(a.model, a.device, a.limit) if a.cmd == "run" else cmd_score(a.model)


if __name__ == "__main__":
    main()
