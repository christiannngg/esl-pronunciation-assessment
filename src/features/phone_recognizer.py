"""Sprint 11 / US 11.4: a pretrained CTC phoneme recognizer as an independent channel ("what sound did the learner actually make?").

Everything in this file is numpy only, so it can be unit-tested without torch. Running the recognizer itself (torch, transformers, the audio) is done by
`src.evaluation.s11_phone_recognizer_run`, which calls these functions.

Pieces
  * `IPA_TO_ARPABET`      eSpeak-IPA output token -> one or two symbols of the 39-phone ARPAbet inventory used everywhere else in the project
  * `decode_ctc`          greedy CTC decoding of frame ids (collapse repeats, drop blanks)
  * `align`               Levenshtein alignment of the heard phones against the canonical phones -> per canonical phone: match / substitution (heard X) / deletion, plus insertions
  * `per`                 phone error rate of an utterance
  * `phone_token_ids`     for every ARPAbet phone, the recognizer tokens that contain it
  * `gop`                 a goodness-of-pronunciation score for one canonical phone from the frame posteriors of its aligned segment

Rules fixed before any number was computed (the plan, US 11.4, "Rules made precise"):
  * Unmapped tokens become `<unk>` and are counted, never silently dropped. `<pad>` is the CTC blank; `<s>`, `</s>` are not phones.
  * Alignment costs: match 0, substitution 1, insertion 1, deletion 1. Ties prefer diagonal (match or substitution), then deletion, then insertion.
    No "near-equivalent" phones are merged (that would be a tuning choice made with test data in sight).
  * GOP, primary: for the frames of the phone's MFA segment, share = sum of the posteriors of the phone's tokens / (1 - blank posterior); `gop_mean` is the mean over those frames of log(share + 1e-8).
    `gop_max` (the largest frame share, as a log) is reported as a sensitivity row and never selects anything.
"""
from __future__ import annotations

import math
import re
from typing import Iterable, Optional, Sequence

import numpy as np

ARPABET39 = frozenset({
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY", "F", "G", "HH", "IH", "IY",
    "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH", "T", "TH", "UH", "UW", "V", "W", "Y",
    "Z", "ZH"})
UNK = "<unk>"
NOT_PHONES = frozenset({"<pad>", "<s>", "</s>"})   # CTC blank (<pad>) and sentence markers
EPS = 1e-8

# eSpeak IPA tokens of facebook/wav2vec2-{lv-60,xlsr-53}-espeak-cv-ft that occur in English -> ARPAbet. Tokens that are not listed map to <unk>.
# Known ambiguities, stated rather than tuned: "ɾ" (flap) -> D (canonical T or D in "water"); "a" -> AA (eSpeak uses it for several vowels); "ʔ" (glottal stop) is unmapped.
IPA_TO_ARPABET: dict[str, tuple[str, ...]] = {
    # vowels
    "i": ("IY",), "iː": ("IY",), "i:": ("IY",),
    "ɪ": ("IH",), "ᵻ": ("IH",),
    "e": ("EY",), "eː": ("EY",), "e:": ("EY",), "e̞": ("EY",), "eɪ": ("EY",), "ɛɪ": ("EY",),
    "ɛ": ("EH",), "ɛː": ("EH",),
    "æ": ("AE",),
    "a": ("AA",), "aː": ("AA",), "ä": ("AA",),
    "ɑ": ("AA",), "ɑː": ("AA",), "ɑ:": ("AA",), "ɒ": ("AA",),
    "ɔ": ("AO",), "ɔː": ("AO",), "ɔ:": ("AO",),
    "o": ("OW",), "oː": ("OW",), "o:": ("OW",), "oʊ": ("OW",), "əʊ": ("OW",),
    "u": ("UW",), "uː": ("UW",), "u:": ("UW",),
    "ʊ": ("UH",),
    "ʌ": ("AH",), "ɐ": ("AH",), "ə": ("AH",),
    "ɜ": ("ER",), "ɜː": ("ER",), "ɚ": ("ER",),
    "aɪ": ("AY",), "aʊ": ("AW",), "ɔɪ": ("OY",), "oɪ": ("OY",),
    # r-coloured vowels, one token in this vocabulary
    "ɑːɹ": ("AA", "R"), "ɔːɹ": ("AO", "R"), "oːɹ": ("AO", "R"), "ɛɹ": ("EH", "R"), "ɪɹ": ("IH", "R"), "ʊɹ": ("UH", "R"),
    "aɪɚ": ("AY", "ER"), "aɪə": ("AY", "AH"), "əl": ("AH", "L"), "n̩": ("AH", "N"), "l̩": ("AH", "L"), "iə": ("IY", "AH"),
    # consonants
    "p": ("P",), "b": ("B",), "t": ("T",), "d": ("D",), "k": ("K",), "ɡ": ("G",), "g": ("G",),
    "f": ("F",), "v": ("V",), "s": ("S",), "z": ("Z",), "ʃ": ("SH",), "ʒ": ("ZH",), "θ": ("TH",), "ð": ("DH",), "h": ("HH",),
    "m": ("M",), "n": ("N",), "ŋ": ("NG",), "l": ("L",), "ɫ": ("L",), "r": ("R",), "ɹ": ("R",), "w": ("W",), "j": ("Y",),
    "ɾ": ("D",),
    "tʃ": ("CH",), "dʒ": ("JH",), "ts": ("T", "S"),
}


def to_arpabet(token: str) -> Optional[tuple[str, ...]]:
    """ARPAbet symbols for one recognizer token, ``()`` for CTC blank / sentence markers, ``None`` when the token has no ARPAbet target."""
    if token in NOT_PHONES:
        return ()
    return IPA_TO_ARPABET.get(token)


def vocab_coverage(vocab: dict[str, int]) -> dict:
    """Which tokens of a recognizer vocabulary map to ARPAbet, which do not, and which ARPAbet phones are reachable. Saved with the results."""
    mapped = {t: to_arpabet(t) for t in vocab}
    return {
        "n_tokens": len(vocab),
        "mapped": sorted(t for t, m in mapped.items() if m),
        "markers": sorted(t for t, m in mapped.items() if m == ()),
        "unmapped": sorted(t for t, m in mapped.items() if m is None),
        "unreachable_arpabet": sorted(ARPABET39 - {p for m in mapped.values() if m for p in m}),
    }


def decode_ctc(frame_ids: Iterable[int], id_to_token: dict[int, str], blank_id: int = 0) -> list[str]:
    """Greedy CTC: collapse repeated ids, drop the blank. Returns recognizer tokens."""
    out, prev = [], None
    for i in frame_ids:
        i = int(i)
        if i != prev and i != blank_id:
            out.append(id_to_token[i])
        prev = i
    return out


def tokens_to_arpabet(tokens: Sequence[str]) -> tuple[list[str], int]:
    """Recognizer tokens -> ARPAbet sequence. Unmapped tokens become ``<unk>`` (one symbol each) and are counted."""
    seq, n_unk = [], 0
    for t in tokens:
        m = to_arpabet(t)
        if m is None:
            seq.append(UNK)
            n_unk += 1
        else:
            seq.extend(m)
    return seq, n_unk


def _dp(heard: Sequence[str], canon: Sequence[str]) -> np.ndarray:
    n, m = len(canon), len(heard)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j - 1] + (canon[i - 1] != heard[j - 1]), d[i - 1, j] + 1, d[i, j - 1] + 1)
    return d


def align(heard: Sequence[str], canon: Sequence[str]) -> dict:
    """Levenshtein alignment of the heard phones against the canonical phones.

    Returns ``{"outcome": [...], "heard": [...], "insertions": [...], "distance": int}`` where, for every canonical phone i,
    ``outcome[i]`` is ``match``, ``substitution`` or ``deletion``; ``heard[i]`` is the aligned heard symbol (``None`` for a deletion);
    ``insertions[i]`` is the number of heard phones inserted before canonical phone i (``insertions[n]`` after the last one).
    """
    n, m = len(canon), len(heard)
    d = _dp(heard, canon)
    outcome, hrd, ins = [None] * n, [None] * n, [0] * (n + 1)
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (canon[i - 1] != heard[j - 1]):
            outcome[i - 1] = "match" if canon[i - 1] == heard[j - 1] else "substitution"
            hrd[i - 1] = heard[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            outcome[i - 1] = "deletion"
            i -= 1
        else:
            ins[i] += 1
            j -= 1
    return {"outcome": outcome, "heard": hrd, "insertions": ins, "distance": int(d[n, m])}


def per(heard: Sequence[str], canon: Sequence[str]) -> float:
    """Phone error rate: edit distance over the number of canonical phones (nan for an empty canonical sequence)."""
    return float(_dp(heard, canon)[len(canon), len(heard)]) / len(canon) if len(canon) else float("nan")


def is_mismatch(outcome: str) -> bool:
    """A canonical phone counts as 'not heard as intended' when it was substituted or deleted."""
    return outcome in ("substitution", "deletion")


def phone_token_ids(token_to_id: dict[str, int]) -> dict[str, list[int]]:
    """For every ARPAbet phone, the ids of the recognizer tokens whose mapping contains it (a token such as ``ɑːɹ`` serves both AA and R)."""
    out: dict[str, list[int]] = {p: [] for p in ARPABET39}
    for tok, i in token_to_id.items():
        for p in set(to_arpabet(tok) or ()):
            out[p].append(i)
    return out


def gop(posteriors: np.ndarray, ids: Sequence[int], start_s: float, end_s: float, blank_id: int = 0, frame_s: float = 0.02) -> dict:
    """Goodness of pronunciation of one canonical phone.

    ``posteriors`` is (frames, vocab) softmax output. The segment covers frames floor(start/frame_s) .. ceil(end/frame_s) - 1 (clipped to the utterance,
    at least one frame). ``share`` per frame is the phone's token mass over the non-blank mass; ``gop_mean`` is the mean log share, ``gop_max`` the log of the largest share.
    """
    T = posteriors.shape[0]
    if T == 0 or not len(ids):
        return {"gop_mean": float("nan"), "gop_max": float("nan"), "n_frames": 0}
    a = int(math.floor(start_s / frame_s))
    b = int(math.ceil(end_s / frame_s))
    a = min(max(a, 0), T - 1)
    b = min(max(b, a + 1), T)
    seg = posteriors[a:b]
    share = seg[:, list(ids)].sum(axis=1) / np.maximum(1.0 - seg[:, blank_id], EPS)
    share = np.clip(share, 0.0, 1.0)
    return {"gop_mean": float(np.log(share + EPS).mean()), "gop_max": float(np.log(share.max() + EPS)), "n_frames": int(b - a)}


_STRESS = re.compile(r"\d")


def canon_base(symbol: str) -> str:
    """'IH1' -> 'IH' (the recognizer has no stress)."""
    return _STRESS.sub("", symbol).upper()


def logit(p, eps: float = 1e-4):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def fusion_from_decision(fusion: dict, prob, gop_mean, mismatch) -> tuple[np.ndarray, np.ndarray]:
    """Apply the fitted fusion of `us114_A_decision.json` (`fusion` entry) with numpy only: (probability of error, flag at the stored threshold).

    Features: [logit(MT-GN15 probability), gop_mean, mismatch]; a missing GOP is replaced by the stored training median.
    """
    g = np.asarray(gop_mean, float)
    g = np.where(np.isnan(g), fusion["gop_fill"], g)
    x = np.column_stack([logit(prob), g, np.asarray(mismatch, float)])
    z = (x - np.asarray(fusion["scaler_mean"])) / np.asarray(fusion["scaler_scale"])
    score = 1.0 / (1.0 + np.exp(-(z @ np.asarray(fusion["coef"]) + fusion["intercept"])))
    return score, score > fusion["threshold"]
