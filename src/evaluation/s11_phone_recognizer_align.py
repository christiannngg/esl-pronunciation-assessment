"""Sprint 11 / US 11.4, Evaluation E: does an independent CTC forced alignment notice a badly aligned recording?

    python -m src.evaluation.s11_phone_recognizer_align run [--model lv60] [--device cpu]   # needs torch + the 30 live TextGrids in results/tables/serving/mfa_live
    python -m src.evaluation.s11_phone_recognizer_align summarize                           # pandas only

Rules fixed before the run (plan, US 11.4, Evaluation E):
  * Clips: the 30 clips of `align_sensitivity.csv` (the Sprint 9 sample; it already contains the labelled failure `096490020`, so n = 30, not 31 as the first draft of the plan said).
    Alignment under test: the live MFA TextGrid the demo uses (`results/tables/serving/mfa_live/<utt>.TextGrid`), read with `words_from_textgrid` against the stored canonical phones.
  * CTC forced alignment: a numpy Viterbi over the recognizer's log-posteriors (same result as `torchaudio.functional.forced_align`, without the extra dependency), targets = the canonical phones
    of the utterance in order. A canonical phone is mapped to the one recognizer token, among those that map to it, with the largest total posterior mass in the clip; phones with no token are
    skipped. A phone's CTC time = the middle of the frames the Viterbi path spends on its token (frame = 0.02 s).
  * Disagreement of a phone = 0 if its CTC time lies inside the MFA interval of that phone, else the distance to the nearest edge. Disagreement of a clip = the maximum over its phones; `n_over_100ms` = phones above 0.1 s.
  * Warning rule (fixed now, not tuned): a clip is flagged if its disagreement is at least 0.30 s.
  * Known bad clip: `096490020` only (Sprint 9: the one clip whose alignment shifts the model's flags, 7 of 16 flip, boundaries 0.6 to 1.0 s apart). Everything else is of unknown quality; a flagged clip other
    than `096490020` counts as a false alarm even though its live and stored MFA alignments may also disagree (listed in the table with their Sprint 9 boundary difference, so the reader can judge).
  * Adoption (plan rule): a warning is adopted only if it flags the known bad clip with at most 2 false alarms. Descriptive only: n = 30 with one known bad clip. Also reported: Spearman correlation of clip
    disagreement with the Sprint 9 live-vs-stored boundary difference.
Output (results/tables/s11/): us114_E_phones.csv.gz, us114_E_clips.csv, us114_E_decision.json.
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
FRAME_S = 0.02
THRESHOLD_S = 0.30
KNOWN_BAD = "096490020"


def ctc_force_align(log_probs: np.ndarray, targets: list[int], blank: int) -> list[tuple[int, int]]:
    """Viterbi CTC alignment. log_probs (T, C); returns (first_frame, last_frame) of each target token (inclusive). Raises ValueError if the targets do not fit in T frames."""
    T, L = log_probs.shape[0], len(targets)
    ext = [blank]
    for t in targets:
        ext += [t, blank]
    S = len(ext)
    NEG = -1e30
    dp = np.full((T, S), NEG)
    bp = np.zeros((T, S), dtype=np.int8)
    dp[0, 0] = log_probs[0, blank]
    if S > 1:
        dp[0, 1] = log_probs[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            best, arg = dp[t - 1, s], 0
            if s >= 1 and dp[t - 1, s - 1] > best:
                best, arg = dp[t - 1, s - 1], 1
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2] and dp[t - 1, s - 2] > best:
                best, arg = dp[t - 1, s - 2], 2
            dp[t, s] = best + log_probs[t, ext[s]] if best > NEG / 2 else NEG
            bp[t, s] = arg
    end = S - 1 if S == 1 or dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    if dp[T - 1, end] <= NEG / 2:
        raise ValueError(f"{L} targets do not fit in {T} frames")
    path = np.zeros(T, dtype=int)
    s = end
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= bp[t, s]
    spans = []
    for i in range(L):
        frames = np.where(path == 2 * i + 1)[0]
        spans.append((int(frames[0]), int(frames[-1])))
    return spans


def token_for_phones(post: np.ndarray, ids_of: dict[str, list[int]], phones: list[str]) -> list[int | None]:
    """The recognizer token chosen for each canonical phone: among its candidates, the one with the largest total posterior mass in the clip (None if no token)."""
    mass = post.sum(axis=0)
    out = []
    for p in phones:
        c = ids_of.get(p, [])
        out.append(max(c, key=lambda i: mass[i]) if c else None)
    return out


def disagreement(ctc_time: float, mfa_start: float, mfa_end: float) -> float:
    return max(0.0, mfa_start - ctc_time, ctc_time - mfa_end)


def clip_table(phones: pd.DataFrame, s9: pd.DataFrame, threshold: float = THRESHOLD_S, known_bad: str = KNOWN_BAD) -> pd.DataFrame:
    g = phones.groupby("utt").agg(n_phones=("canon", "size"), n_used=("d", "count"), max_disagreement_s=("d", "max"), n_over_100ms=("d", lambda x: int((x > 0.1).sum()))).reset_index()
    g = g.merge(s9[["utt", "max_boundary_ms", "flags_changed"]], on="utt", how="left")
    g["flagged"] = g.max_disagreement_s >= threshold
    g["known_bad"] = g.utt == known_bad
    return g.sort_values("max_disagreement_s", ascending=False).reset_index(drop=True)


def decide(clips: pd.DataFrame) -> dict:
    caught = bool(clips[clips.known_bad].flagged.all()) if clips.known_bad.any() else False
    false_alarms = int((clips.flagged & ~clips.known_bad).sum())
    rho = float(pd.Series(clips.max_disagreement_s).corr(pd.Series(clips.max_boundary_ms), method="spearman"))
    return {"threshold_s": THRESHOLD_S, "clips": int(len(clips)), "known_bad_flagged": caught, "false_alarms": false_alarms, "flagged_total": int(clips.flagged.sum()),
            "adopt_warning": bool(caught and false_alarms <= 2), "spearman_with_sprint9_boundary_diff": rho}


def cmd_run(model: str, device: str | None) -> None:
    import soundfile as sf
    import torch

    from src.evaluation import s11_phone_recognizer_run as RUN
    from src.serving import heldout_replay as H
    from src.serving.aligner import words_from_textgrid
    from src.serving.parity import ALI, words_of

    audio_dir = H.load_tables()["audio_dir"]
    s9 = pd.read_csv(SERVING / "align_sensitivity.csv", dtype={"utt": str})
    W = pd.read_csv(ALI / "so762_words.csv.gz", dtype={"utt_id": str})
    P = pd.read_csv(ALI / "so762_phones.csv.gz", dtype={"utt_id": str})
    fe, rec, device = RUN.load_recognizer(model, device)
    tok2id, id2tok, blank = RUN.load_vocab(model)
    ids_of = PR.phone_token_ids(tok2id)
    rows = []
    for utt in s9.utt:
        stored = words_of(utt, W, P)
        canon = [{"text": w["word"], "phones": [p["phone"] for p in w["phones"]]} for w in stored]
        live = words_from_textgrid(SERVING / "mfa_live" / f"{utt}.TextGrid", canon)
        flat = [(w["word"], p) for w in live for p in w["phones"]]
        names = [PR.canon_base(p["phone"]) for _, p in flat]
        wav, sr = sf.read(str(audio_dir / f"{utt}.wav"), dtype="float32")
        assert sr == 16000, f"{utt}: {sr} Hz"
        wav = wav.mean(axis=1) if wav.ndim > 1 else wav
        with torch.no_grad():
            logits = rec(fe(wav, sampling_rate=16000, return_tensors="pt").input_values.to(device)).logits[0].float()
        logp = torch.log_softmax(logits, dim=-1).cpu().numpy()
        post = np.exp(logp)
        toks = token_for_phones(post, ids_of, names)
        keep = [i for i, t in enumerate(toks) if t is not None]
        spans = ctc_force_align(logp, [toks[i] for i in keep], blank)
        by_i = dict(zip(keep, spans))
        for i, (word, p) in enumerate(flat):
            if i in by_i:
                a, b = by_i[i]
                ctc_t = (a + b + 1) / 2 * FRAME_S
                d = disagreement(ctc_t, float(p["start"]), float(p["end"]))
            else:
                ctc_t, d = np.nan, np.nan
            rows.append({"utt": utt, "word": word, "i": i, "canon": names[i], "mfa_start": p["start"], "mfa_end": p["end"], "ctc_time": ctc_t, "d": d})
        print(utt, len(flat), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "us114_E_phones.csv.gz", index=False)
    cmd_summarize()


def cmd_summarize() -> None:
    ph = pd.read_csv(OUT / "us114_E_phones.csv.gz", dtype={"utt": str})
    s9 = pd.read_csv(SERVING / "align_sensitivity.csv", dtype={"utt": str})
    clips = clip_table(ph, s9)
    clips.to_csv(OUT / "us114_E_clips.csv", index=False)
    dec = decide(clips)
    (OUT / "us114_E_decision.json").write_text(json.dumps(dec, indent=1))
    print(clips.to_string(index=False))
    print(json.dumps(dec, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summarize"])
    ap.add_argument("--model", default="lv60")
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"])
    a = ap.parse_args(argv)
    cmd_run(a.model, a.device) if a.cmd == "run" else cmd_summarize()


if __name__ == "__main__":
    main()
