"""Sprint 11 / US 11.4, Evaluation D: can the recognizer's phone error rate (PER) tell that the wrong sentence was read?

    python -m src.evaluation.s11_phone_recognizer_guard run [--set calibrate|validate] [--device cpu]   # recognizer on the 52 + 49 held-out clips (needs torch; Mac or lab)
    python -m src.evaluation.s11_phone_recognizer_guard analyze                                         # pandas only: calibrate on the tuning set, report on the validation set

Same clips, same pairs and same wording as `src.serving.mismatch_check`: matched = a clip against the sentence its speaker read, mismatched = the same clip against
another test sentence (shifts 7, 19, 31). Nothing is re-selected.

Rules fixed before the run (plan, US 11.4, Evaluation D):
  * PER of one pair = Levenshtein distance between the recognized phone string of the clip and the canonical phones of the prompt, divided by the number of canonical phones
    (`phone_recognizer.per`). Canonical phones of a prompt = the canonical phones of the utterance the prompt text came from (SpeechOcean762 alignment table).
  * Threshold chosen on the tuning set (`mismatch_selection.csv`): the 95th percentile of PER over its matched pairs (same rule as the current guard, so the false-alarm rate on
    matched tuning clips is fixed at about 5%); the guard fires when PER >= threshold. Nothing is fitted on the validation set.
  * Compared on the untouched validation set (`mismatch_validate_*`) with the frozen current guard (`guard.DEFAULT_RULES`): catch rate = share of mismatched pairs flagged,
    false-alarm rate = share of matched pairs flagged. Three systems: `guard` (current), `per` (replace), `either` (guard OR per, combine).
  * Adoption (plan rule): replace or combine only if the catch rate is higher at a false-alarm rate no worse than the current guard's. Counts are shown with their denominators;
    49 matched and 147 mismatched pairs, so no intervals are claimed beyond the Wilson interval printed with each rate.
Output (results/tables/s11/): us114_D_heard_{calibrate,validate}.csv, us114_D_pairs_{calibrate,validate}.csv, us114_D_summary.csv, us114_D_decision.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import phone_recognizer as PR

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "tables" / "s11"
SERVING = REPO / "results" / "tables" / "serving"
ALIGN = REPO / "data" / "processed" / "alignments" / "so762_phones.csv.gz"
FP_RATE = 0.05


def tag(which: str) -> str:
    return "" if which == "calibrate" else "_validate"


def key(x) -> str:
    return str(int(x))


def canonical_by_utt(utt_ids: set[str], align_path: Path = ALIGN) -> dict[str, list[str]]:
    a = pd.read_csv(align_path, dtype={"utt_id": str})
    a["key"] = a.utt_id.map(key)
    a = a[a.key.isin({key(u) for u in utt_ids})].sort_values(["key", "word_idx", "phone_idx"])
    return {k: [PR.canon_base(p) for p in g.phone] for k, g in a.groupby("key")}


def pair_table(features: pd.DataFrame, selection: pd.DataFrame, heard: dict[str, list[str]], canon: dict[str, list[str]]) -> pd.DataFrame:
    """One row per alignment pair with its PER. `features` is mismatch(_validate)_features.csv."""
    utt_of = {r.prompt_id: key(r.utt_id) for r in selection.itertuples()}
    d = features.copy()
    d["utt_key"] = d.utt_id.map(key)
    d["per"] = [PR.per(heard[u], canon[utt_of[p]]) for u, p in zip(d.utt_key, d.prompt_id)]
    return d


def guard_flags(d: pd.DataFrame) -> np.ndarray:
    from src.serving.guard import DEFAULT_RULES
    return np.array([st == "aligned" and any(r.fires(row) for r in DEFAULT_RULES) for st, row in zip(d.status, d.to_dict("records"))]) | (d.status == "rejected").to_numpy()


def choose_threshold(d: pd.DataFrame, fp_rate: float = FP_RATE) -> float:
    return float(np.quantile(d[d.kind == "matched"].per, 1 - fp_rate))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def summarize(d: pd.DataFrame, threshold: float) -> pd.DataFrame:
    g = guard_flags(d)
    p = (d.per >= threshold).to_numpy()
    systems = {"guard": g, "per": p, "either": g | p}
    rows = []
    for name, f in systems.items():
        for kind, label in (("mismatched", "catch_rate"), ("matched", "false_alarm_rate")):
            m = (d.kind == kind).to_numpy()
            k, n = int(f[m].sum()), int(m.sum())
            lo, hi = wilson(k, n)
            rows.append({"system": name, "rate": label, "flagged": k, "pairs": n, "value": k / n, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def decide(summary: pd.DataFrame) -> dict:
    get = lambda s, r: float(summary[(summary.system == s) & (summary.rate == r)].value.iloc[0])
    out = {}
    for s in ("per", "either"):
        out[s] = {"catch": get(s, "catch_rate"), "false_alarm": get(s, "false_alarm_rate"),
                  "adopt": bool(get(s, "catch_rate") > get("guard", "catch_rate") and get(s, "false_alarm_rate") <= get("guard", "false_alarm_rate"))}
    out["guard"] = {"catch": get("guard", "catch_rate"), "false_alarm": get("guard", "false_alarm_rate")}
    return out


def cmd_run(which: str, model: str, device: str | None) -> None:
    import soundfile as sf
    import torch

    from src.evaluation import s11_phone_recognizer_run as RUN
    from src.serving import heldout_replay as H

    audio_dir = H.load_tables()["audio_dir"]
    sel = pd.read_csv(SERVING / f"mismatch{tag(which)}_selection.csv", dtype={"utt_id": str})
    fe, rec, device = RUN.load_recognizer(model, device)
    _, id2tok, blank = RUN.load_vocab(model)
    rows = []
    for r in sel.itertuples():
        wav, sr = sf.read(str(audio_dir / f"{r.utt_id}.wav"), dtype="float32")
        assert sr == 16000, f"{r.utt_id}: {sr} Hz"
        wav = wav.mean(axis=1) if wav.ndim > 1 else wav
        with torch.no_grad():
            logits = rec(fe(wav, sampling_rate=16000, return_tensors="pt").input_values.to(device)).logits[0].float()
        heard, _ = PR.tokens_to_arpabet(PR.decode_ctc(logits.argmax(-1).cpu().numpy(), id2tok, blank))
        rows.append({"utt_id": r.utt_id, "heard": " ".join(heard)})
        print(which, r.utt_id, len(heard), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"us114_D_heard_{which}.csv", index=False)


def load_set(which: str) -> pd.DataFrame:
    sel = pd.read_csv(SERVING / f"mismatch{tag(which)}_selection.csv", dtype={"utt_id": str})
    feats = pd.read_csv(SERVING / f"mismatch{tag(which)}_features.csv", dtype={"utt_id": str})
    h = pd.read_csv(OUT / f"us114_D_heard_{which}.csv", dtype={"utt_id": str}, keep_default_na=False)
    heard = {key(u): s.split() for u, s in zip(h.utt_id, h.heard)}
    canon = canonical_by_utt(set(sel.utt_id))
    return pair_table(feats, sel, heard, canon)


def cmd_analyze() -> None:
    cal, val = load_set("calibrate"), load_set("validate")
    thr = choose_threshold(cal)
    cal.to_csv(OUT / "us114_D_pairs_calibrate.csv", index=False)
    val.to_csv(OUT / "us114_D_pairs_validate.csv", index=False)
    s = summarize(val, thr)
    s.to_csv(OUT / "us114_D_summary.csv", index=False)
    dec = decide(s) | {"threshold": thr, "tuning_matched_per_median": float(cal[cal.kind == "matched"].per.median()),
                       "tuning_mismatched_per_median": float(cal[cal.kind == "mismatched"].per.median())}
    (OUT / "us114_D_decision.json").write_text(json.dumps(dec, indent=1))
    print(f"PER threshold (tuning set, 95th pct of matched): {thr:.4f}")
    print(s.to_string(index=False))
    print(json.dumps(dec, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("--set", dest="which", choices=["calibrate", "validate"])
    ap.add_argument("--model", default="lv60")
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"])
    a = ap.parse_args(argv)
    if a.cmd == "run":
        for w in ([a.which] if a.which else ["calibrate", "validate"]):
            cmd_run(w, a.model, a.device)
    else:
        cmd_analyze()


if __name__ == "__main__":
    main()
