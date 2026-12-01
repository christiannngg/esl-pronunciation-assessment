"""US 11.7: CPU latency and memory of what the demo could serve, on real SpeechOcean762 validation clips.

    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 python -m src.serving.time_us117 --n 8
    ... --baseline results/models/baseline/b_serving.joblib      (default; skipped when the file is missing)

Uses the stored Sprint 2 alignments (not MFA), so it times scoring only, and loads one component at a time so each peak memory is its own.
For every component: load time, resident memory after loading (MB), median / max seconds per clip over --n clips.
    mt_gn15      the served checkpoint (WavLM encoder + heads)
    baseline_b   MFCC / pitch features + the saved random forests
    recognizer   facebook/wav2vec2-lv-60-espeak-cv-ft (the "heard as" display; ~1.2 GB download on first use)
The composite of US 11.5 needs a SECOND WavLM encoder of the same size as mt_gn15, so its serving cost is estimated as
mt_gn15 + mt_gn15 + recognizer (the composite also needs the recognizer's GOP at inference); this is an estimate, not a measurement.
Writes results/tables/s11/us117_timing.json.
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.serving.settings import Settings
from src.utils.paths import get_data_root

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "tables" / "s11" / "us117_timing.json"


def rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if peak > 1e9 else peak / 1024      # macOS reports bytes, Linux kilobytes


def clips(n: int):
    import soundfile as sf
    from src.features.mfcc import audio_path
    ali = get_data_root() / "processed" / "alignments"
    W = pd.read_csv(ali / "so762_words.csv.gz", dtype={"utt_id": str}).sort_values(["utt_id", "word_idx"])
    P = pd.read_csv(ali / "so762_phones.csv.gz", dtype={"utt_id": str}).sort_values(["utt_id", "word_idx", "phone_idx"])
    split = pd.read_csv(REPO / "data" / "splits" / "so762_speakers.csv", dtype={"speaker": str})
    val = set(split[split.split == "val"].speaker)
    from src.data.loaders import load_so762
    speaker = load_so762(with_audio_info=False).utts.set_index("utt_id")["speaker"].astype(str)
    out = []
    for u in W["utt_id"].drop_duplicates():
        if speaker.get(u) not in val:
            continue
        words = [{"word": w.word, "start": w.start, "end": w.end,
                  "phones": [{"phone": p.phone, "start": p.start, "end": p.end} for p in P[(P.utt_id == u) & (P.word_idx == w.word_idx)].itertuples()]}
                 for w in W[W.utt_id == u].itertuples()]
        y, _ = sf.read(audio_path("so762", u), dtype="float32")
        out.append((u, y, words))
        if len(out) == n:
            break
    return out


def timed(label: str, load, run, data) -> dict:
    t0 = time.perf_counter()
    obj = load()
    load_s = time.perf_counter() - t0
    mem = rss_mb()
    run(obj, data[0])                                           # warm-up, not counted
    secs = []
    for item in data:
        t0 = time.perf_counter()
        run(obj, item)
        secs.append(time.perf_counter() - t0)
    r = {"component": label, "load_s": round(load_s, 1), "rss_mb_after_load_and_run": round(max(mem, rss_mb())), "n_clips": len(secs),
         "median_s": round(statistics.median(secs), 3), "max_s": round(max(secs), 3), "mean_clip_s": round(float(np.mean([len(d[1]) / 16000 for d in data])), 2)}
    print(json.dumps(r), flush=True)
    return r


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--only", choices=["mt_gn15", "baseline_b", "recognizer"])
    ap.add_argument("--baseline", type=Path, default=Settings().baseline)
    a = ap.parse_args(argv)
    data = clips(a.n)
    results = []
    # one component per process keeps the peak memory honest: run each with --only when comparing precisely
    if a.only in (None, "baseline_b") and a.baseline.is_file():
        from src.serving.baseline import BaselineScorer
        results.append(timed("baseline_b", lambda: BaselineScorer(a.baseline), lambda m, d: m.predict(d[1], d[2]), data))
    if a.only in (None, "recognizer"):
        from src.serving.heard import HeardRecognizer
        results.append(timed("recognizer", lambda: HeardRecognizer("cpu"), lambda m, d: m.heard(d[1], d[2]), data))
    if a.only in (None, "mt_gn15"):
        from src.serving.model import PronunciationModel
        s = Settings()
        results.append(timed("mt_gn15", lambda: PronunciationModel(s.checkpoint, s.stats, "cpu", s.decision), lambda m, d: m.predict(d[1], d[2]), data))
    by = {r["component"]: r for r in results}
    if {"mt_gn15", "recognizer"} <= set(by):
        est = {"estimate": "composite = 2 x mt_gn15 + recognizer", "median_s": round(2 * by["mt_gn15"]["median_s"] + by["recognizer"]["median_s"], 3),
               "rss_mb_at_least": by["mt_gn15"]["rss_mb_after_load_and_run"] * 2 + by["recognizer"]["rss_mb_after_load_and_run"]}
        print(json.dumps(est))
        results.append(est)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
