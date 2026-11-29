"""Sprint 11 / US 11.4, Evaluation C: does the phoneme-recognizer channel notice the 18 planted substitutions?

    python -m src.evaluation.s11_phone_recognizer_planted run --dir data/external/planted_reads --model lv60 [--device cpu]
    python -m src.evaluation.s11_phone_recognizer_planted summarize        # re-summarises the saved per-phone table (no model needed)

Needs the whole serving stack (MFA, the MT-GN15 checkpoint) plus torch and transformers, so it runs where the demo runs (the Mac; use
`KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` there, more threads crashed torch). Each of the 36 reads goes through `POST /assess` exactly as in
`src.serving.planted_check`, so the canonical phones, their MFA segments and the MT-GN15 probabilities are the ones the demo uses; the same audio then goes through the recognizer.

Rules fixed before the run (plan, US 11.4, "Rules made precise"):
  * Target phone = the first phone of the target word whose base label equals the planted phone (as in `planted_check.extract`). All other phones of the clip are controls.
  * Recognizer "mismatch" = substitution or deletion of the canonical phone (as in Evaluation A). "Heard as intended-error" = a substitution whose heard phone is the planted one
    (DH->D, V->W, TH->S, TH->T, IH->IY, CH->SH).
  * Systems per phone: `mt` = probability above the served s11 threshold (stats.json, 0.075); `mismatch`; `fusion` = the Evaluation A fusion with its stored coefficients and threshold
    (fitted on validation only); all three use the same phones.
  * Reported per substitution and condition: how many of the 3 reads have the target flagged by each system, how many were heard as the planted phone, and the number of control phones
    flagged per read. n = 3 reads per cell, 18 per condition: counts only, no intervals and no test. One speaker imitating errors, so this tests whether the channel responds, not how accurate it is.
Output (results/tables/s11/): us114_C_phones.csv.gz, us114_C_reads.csv, us114_C_summary.csv.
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
DECISION = OUT / "us114_A_decision.json"
# the phone the planted read says instead (planted_check.SUBS "heard_as")
PLANTED_AS = {"s1": "D", "s2": "W", "s3": "S", "s4": "T", "s5": "IY", "s6": "SH"}


def phones_of(assessment: dict) -> list[dict]:
    """Flat canonical phone list of one /assess response, in order."""
    rows = []
    for wi, w in enumerate(assessment["words"]):
        for pi, p in enumerate(w["phones"]):
            rows.append({"word_idx": wi, "word": w["text"], "phone_idx": pi, "canon": PR.canon_base(p["phone"]), "start": p["start"], "end": p["end"],
                         "prob": p["mispronunciation_probability"], "score": p["score"], "mt_flagged_served": bool(p["flagged"])})
    return rows


def target_index(rows: list[dict], word: str, phone: str) -> int | None:
    """Row of the first phone of the target word whose base label is the planted phone (None if the word or phone is missing)."""
    base = PR.canon_base(phone)
    for i, r in enumerate(rows):
        if r["word"].lower() == word and r["canon"] == base:
            return i
    return None


def score_phones(rows: list[dict], heard: list[str], post: np.ndarray, ids_of: dict, blank: int, fusion: dict, mt_threshold: float, frame_s: float = 0.02) -> pd.DataFrame:
    al = PR.align(heard, [r["canon"] for r in rows])
    out = []
    for r, outcome, hrd in zip(rows, al["outcome"], al["heard"]):
        g = PR.gop(post, ids_of.get(r["canon"], []), r["start"], r["end"], blank, frame_s)
        out.append(r | {"outcome": outcome, "heard": hrd, "mismatch": int(PR.is_mismatch(outcome)), **g})
    d = pd.DataFrame(out)
    d["fusion_score"], flag = PR.fusion_from_decision(fusion, d["prob"], d["gop_mean"], d["mismatch"])
    d["fusion_flag"] = flag
    d["mt_flag"] = d["prob"] > mt_threshold
    return d


def summarize(phones: pd.DataFrame, reads: pd.DataFrame) -> pd.DataFrame:
    """Per substitution and condition, plus an 'all' row per condition. `reads` has one row per read (read, sub, condition, target_* flags); `phones` the per-phone table with `read` and `is_target`."""
    ctrl = phones[~phones.is_target].groupby("read").agg(control_phones=("canon", "size"), control_mismatch=("mismatch", "sum"), control_fusion=("fusion_flag", "sum"), control_mt=("mt_flag", "sum")).reset_index()
    r = reads.merge(ctrl, on="read", how="left")
    cols = {"reads": ("read", "size"), "target_mt": ("target_mt_flag", "sum"), "target_mismatch": ("target_mismatch", "sum"), "target_heard_planted": ("target_heard_planted", "sum"),
            "target_fusion": ("target_fusion_flag", "sum"), "control_phones": ("control_phones", "sum"), "control_mt": ("control_mt", "sum"),
            "control_mismatch": ("control_mismatch", "sum"), "control_fusion": ("control_fusion", "sum")}
    by = r.groupby(["sub", "condition"]).agg(**cols).reset_index()
    allc = r.groupby("condition").agg(**cols).reset_index().assign(sub="all")
    s = pd.concat([by, allc[by.columns]], ignore_index=True)
    s["control_fusion_per_read"] = s["control_fusion"] / s["reads"]
    s["control_mt_per_read"] = s["control_mt"] / s["reads"]
    s["control_mismatch_pct"] = 100 * s["control_mismatch"] / s["control_phones"]
    return s


def cmd_run(directory: Path, model: str, device: str | None, out: Path = OUT) -> None:
    import soundfile as sf
    import torch
    from fastapi.testclient import TestClient

    from src.evaluation import s11_phone_recognizer_run as RUN
    from src.serving.api import create_app
    from src.serving.bootstrap import build_service
    from src.serving.planted_check import OUT as PC_OUT
    from src.serving.planted_check import SUBS
    from src.serving.settings import Settings

    dec = json.loads(DECISION.read_text())
    stats = json.loads((REPO / "serving" / "stats.json").read_text())
    mt_threshold = float(stats["decision_s11"]["phone_flag"]["threshold"])
    fe, rec, device = RUN.load_recognizer(model, device)
    tok2id, id2tok, blank = RUN.load_vocab(model)
    ids_of = PR.phone_token_ids(tok2id)
    sheet = pd.read_csv(PC_OUT / "planted_sheet.csv")
    subs = {s["id"]: s for s in SUBS}
    files = {p.stem: p for p in directory.iterdir() if p.is_file() and not p.name.startswith(".")}
    missing = [r for r in sheet.read if r not in files]
    if missing:
        raise SystemExit(f"missing recordings for: {missing}")
    settings = Settings.from_env()
    phone_tabs, read_rows = [], []
    with TestClient(create_app(service=build_service(settings), settings=settings)) as client:
        for r in sheet.itertuples():
            path = files[r.read]
            resp = client.post("/assess", files={"audio": (path.name, path.read_bytes(), "application/octet-stream")}, data={"prompt_id": r.prompt_id})
            if resp.status_code != 200:
                print(r.read, "HTTP", resp.status_code, resp.json().get("error"))
                continue
            rows = phones_of(resp.json())
            wav, sr = sf.read(str(path), dtype="float32")
            assert sr == 16000, f"{path.name}: {sr} Hz"
            wav = wav.mean(axis=1) if wav.ndim > 1 else wav
            with torch.no_grad():
                logits = rec(fe(wav, sampling_rate=16000, return_tensors="pt").input_values.to(device)).logits[0].float()
            post = torch.softmax(logits, dim=-1).cpu().numpy()
            heard, _ = PR.tokens_to_arpabet(PR.decode_ctc(post.argmax(axis=1), id2tok, blank))
            d = score_phones(rows, heard, post, ids_of, blank, dec["fusion"], mt_threshold)
            ti = target_index(rows, subs[r.sub]["word"], subs[r.sub]["phone"])
            d["read"], d["sub"], d["condition"] = r.read, r.sub, r.condition
            d["is_target"] = [i == ti for i in range(len(d))]
            phone_tabs.append(d)
            t = d.iloc[ti] if ti is not None else None
            read_rows.append({"read": r.read, "sub": r.sub, "condition": r.condition, "target_word": subs[r.sub]["word"], "planted_as": PLANTED_AS[r.sub],
                              "target_found": t is not None, "target_outcome": None if t is None else t["outcome"], "target_heard": None if t is None else t["heard"],
                              "target_prob": np.nan if t is None else t["prob"], "target_gop_mean": np.nan if t is None else t["gop_mean"],
                              "target_fusion_score": np.nan if t is None else t["fusion_score"],
                              "target_mt_flag": bool(t is not None and t["mt_flag"]), "target_mismatch": int(t is not None and t["mismatch"]),
                              "target_heard_planted": int(t is not None and t["outcome"] == "substitution" and t["heard"] == PLANTED_AS[r.sub]),
                              "target_fusion_flag": bool(t is not None and t["fusion_flag"]), "heard_string": " ".join(heard)})
            print(r.read, r.sub, r.condition, read_rows[-1]["target_outcome"], read_rows[-1]["target_heard"], f"fusion {read_rows[-1]['target_fusion_score']:.3f}", flush=True)
    phones = pd.concat(phone_tabs, ignore_index=True)
    reads = pd.DataFrame(read_rows)
    out.mkdir(parents=True, exist_ok=True)
    phones.to_csv(out / "us114_C_phones.csv.gz", index=False)
    reads.to_csv(out / "us114_C_reads.csv", index=False)
    _write_summary(phones, reads, out)


def _write_summary(phones: pd.DataFrame, reads: pd.DataFrame, out: Path = OUT) -> pd.DataFrame:
    s = summarize(phones, reads)
    s.to_csv(out / "us114_C_summary.csv", index=False)
    print(s.to_string(index=False))
    return s


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summarize"])
    ap.add_argument("--dir", type=Path, default=REPO / "data" / "external" / "planted_reads")
    ap.add_argument("--model", default="lv60")
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"])
    a = ap.parse_args(argv)
    if a.cmd == "run":
        cmd_run(a.dir.expanduser(), a.model, a.device)
    else:
        _write_summary(pd.read_csv(OUT / "us114_C_phones.csv.gz"), pd.read_csv(OUT / "us114_C_reads.csv"))


if __name__ == "__main__":
    main()
