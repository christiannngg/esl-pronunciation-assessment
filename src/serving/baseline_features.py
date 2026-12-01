"""US 11.7: the traditional-feature baseline (B) at serving time.

The training tables (src/features/aggregate.py, src/features/prosody.py) are built from cached per-utterance MFCC and pitch/energy tracks and from the
Sprint 2 forced alignments. At serving time the same numbers are computed from the recording and the aligned words the app already has. Every function
below mirrors one block of those two files, column for column; tests/test_baseline_features.py checks the match against the stored tables when the data
are present.

    sentence_row(F, T, words)  -> (MFCC block, prosody block)   one row per recording
    word_rows(F, T, words)     -> (MFCC block, prosody block)   one row per word
    phone_rows(F, T, words)    -> (MFCC block, prosody block)   one row per phone, in word order

`F` is the (frames, 39) MFCC matrix of the whole recording (`mfcc_from_signal`), `T` the (frames, 3) pitch / voicing / energy track (`frame_track`),
`words` the aligner's output ([{word, start, end, phones: [{phone, start, end}]}]).
"""
from __future__ import annotations

import numpy as np

from src.features.aggregate import DIM, HOP_S, onehot, seg_stats
from src.features.prosody import _gap_features, pros_stats
from src.preprocessing.labels import VOWELS


def _base(symbol: str) -> str:
    return symbol.rstrip("012").upper()


def flat_phones(words: list[dict]) -> list[dict]:
    """Phones in word order with their word index, index inside the word and the word's phone count."""
    out = []
    for wi, w in enumerate(words):
        for pi, p in enumerate(w["phones"]):
            out.append({"phone": _base(p["phone"]), "start": float(p["start"]), "end": float(p["end"]), "word_idx": wi, "phone_idx": pi, "n_in_word": len(w["phones"])})
    return out


def prosody_tracks(samples: np.ndarray):
    """(MFCC matrix, pitch/energy track) of one 16 kHz mono recording; librosa is imported here, not at module load."""
    from src.features.mfcc import mfcc_from_signal
    from src.features.prosody import frame_track
    y = np.asarray(samples, dtype=np.float32)
    return mfcc_from_signal(y), frame_track(y)


def sentence_row(F: np.ndarray, T: np.ndarray, words: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    ph = flat_phones(words)
    dur = len(F) * HOP_S
    mfcc = np.concatenate([seg_stats(F, 0.0, dur), [dur, len(words), len(ph)]])
    st = np.array([w["start"] for w in words], float)
    en = np.array([w["end"] for w in words], float)
    s0, s1 = float(st.min()), float(en.max())
    gaps = np.maximum(st[1:] - en[:-1], 0.0)
    pause_t = float(gaps[gaps >= 0.1].sum())
    speech = max(s1 - s0, 1e-3)
    pd_ = np.array([p["end"] - p["start"] for p in ph])
    wd = en - st
    dur_t = len(T) * HOP_S
    pros = np.concatenate([pros_stats(T, s0, s1),
                           [s0, max(dur_t - s1, 0.0), float((gaps >= 0.1).sum()), float((gaps >= 0.3).sum()), pause_t,
                            pause_t / speech, len(ph) / speech, len(ph) / max(speech - pause_t, 1e-3),
                            pd_.mean(), pd_.std(), wd.mean(), wd.std()]])
    return mfcc.astype(np.float32), pros.astype(np.float32)


def word_rows(F: np.ndarray, T: np.ndarray, words: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    nw = len(words)
    st = np.array([w["start"] for w in words], float)
    en = np.array([w["end"] for w in words], float)
    mf, pr = [], []
    for i, w in enumerate(words):
        d = np.array([p["end"] - p["start"] for p in w["phones"]], float)
        mf.append(np.concatenate([seg_stats(F, w["start"], w["end"]),
                                  [w["end"] - w["start"], len(d), d.mean(), d.std(), len(w["word"]), i / max(nw - 1, 1)]]))
        gp, gn = _gap_features(st, en, i)
        pr.append(np.concatenate([pros_stats(T, w["start"], w["end"]), [gp, gn, float(gp >= 0.1), float(gn >= 0.1)]]))
    return np.vstack(mf).astype(np.float32), np.vstack(pr).astype(np.float32)


def phone_rows(F: np.ndarray, T: np.ndarray, words: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    ph = flat_phones(words)
    n = len(ph)
    st = np.array([p["start"] for p in ph])
    en = np.array([p["end"] for p in ph])
    stats = np.vstack([seg_stats(F, a, b) for a, b in zip(st, en)])
    means = stats[:, :DIM]
    ps = np.vstack([pros_stats(T, a, b) for a, b in zip(st, en)])
    mf, pr = [], []
    for i, p in enumerate(ph):
        dur = en[i] - st[i]
        prev = means[i - 1] if i > 0 else np.zeros(DIM, np.float32)
        nxt = means[i + 1] if i < n - 1 else np.zeros(DIM, np.float32)
        mf.append(np.concatenate([stats[i], [dur, np.log(max(dur, 1e-3))], prev, nxt,
                                  [float(i > 0), float(i < n - 1), float(p["phone_idx"] == 0), float(p["phone_idx"] == p["n_in_word"] - 1),
                                   p["n_in_word"], float(p["phone"] in VOWELS)], onehot(p["phone"])]))
        pp = ps[i - 1] if i > 0 else np.zeros(10, np.float32)
        pn = ps[i + 1] if i < n - 1 else np.zeros(10, np.float32)
        gp, gn = _gap_features(st, en, i)
        pr.append(np.concatenate([ps[i], [pp[1], pp[5], pn[1], pn[5], gp, gn]]))
    return np.vstack(mf).astype(np.float32), np.vstack(pr).astype(np.float32)
