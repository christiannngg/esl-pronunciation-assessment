"""
US 11.5 - context-aware word and phone heads.

The Sprint 6 phone and word heads score each unit from its OWN pooled frames (plus a few side features). A phone is, however, judged against its
neighbours (the sentence it sits in, the word around it), so this module adds ONE small transformer over the phone tokens of an utterance. Its output
is appended to the input of the phone heads (per phone) and of the word head (mean over the phones of the word); the sentence heads are untouched.

    tokens (N, d_in)  = [layer-weighted phone vector, phone side features, (GOP extras)]       N = phones of the whole batch, utterance after utterance
    -> Linear + LayerNorm -> + learned position embedding -> 2-layer pre-norm transformer (padding masked) -> (N, d)
    word context      = mean of the phone contexts of the word (``word_of_phone`` indexes the word units of the batch)

Pure numpy helpers (``batch_context``) are unit-tested without torch; the torch module is built lazily like the other model classes.
"""

from __future__ import annotations

import numpy as np

DEFAULT = {"d": 256, "layers": 2, "heads": 4, "dropout": 0.1, "max_len": 160, "gop": False}


def ctx_settings(model_cfg: dict) -> dict | None:
    """The merged ``model.ctx`` block of a config, or None when the variant has no context head."""
    c = (model_cfg or {}).get("ctx")
    if not c:
        return None
    out = {**DEFAULT, **c}
    if out["d"] % out["heads"]:
        raise ValueError(f"ctx.d ({out['d']}) must be divisible by ctx.heads ({out['heads']})")
    return out


def batch_context(word_idx: np.ndarray, phone_counts: np.ndarray, word_counts: np.ndarray) -> tuple[np.ndarray, int]:
    """Phone -> word index inside a batch.

    word_idx      (N,) word_idx of every phone row of the batch (rows are utterance after utterance, as the pooled units are)
    phone_counts  (B,) phones per utterance;   word_counts (B,) words per utterance (the word table lists word_idx 0..n-1 of every utterance in order)
    -> (word_of_phone (N,), n_words): the position of the phone's word among the word units of the batch.
    """
    word_idx = np.asarray(word_idx, np.int64)
    phone_counts, word_counts = np.asarray(phone_counts, np.int64), np.asarray(word_counts, np.int64)
    if word_idx.shape[0] != int(phone_counts.sum()):
        raise ValueError("word_idx does not cover the phones of the batch")
    offs = np.concatenate([[0], np.cumsum(word_counts)[:-1]])
    out = word_idx + np.repeat(offs, phone_counts)
    for b, (a, e) in enumerate(zip(np.concatenate([[0], np.cumsum(phone_counts)[:-1]]), np.cumsum(phone_counts))):
        if e > a and word_idx[a:e].max() >= word_counts[b]:
            raise ValueError(f"utterance {b}: a phone points to word {int(word_idx[a:e].max())} but the utterance has {int(word_counts[b])}")
    return out, int(word_counts.sum())


def build_context_class():
    import torch
    nn = torch.nn

    class ContextBlock(nn.Module):
        def __init__(self, d_in: int, d: int = 256, layers: int = 2, heads: int = 4, dropout: float = 0.1, max_len: int = 160):
            super().__init__()
            self.d, self.max_len = d, max_len
            self.proj = nn.Sequential(nn.Linear(d_in, d), nn.LayerNorm(d))
            self.pos = nn.Embedding(max_len, d)
            layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)

        def forward(self, tokens, counts, word_of_phone, n_words: int):
            """tokens (N, d_in), counts (B,) phones per utterance -> (phone_ctx (N, d), word_ctx (n_words, d))."""
            counts = [int(c) for c in counts]
            B, L = len(counts), max(counts)
            h = self.proj(tokens)
            pad = h.new_zeros((B, L, self.d))
            mask = torch.ones((B, L), dtype=torch.bool, device=h.device)             # True = padding
            pos = torch.arange(L, device=h.device).clamp(max=self.max_len - 1)
            o = 0
            for b, c in enumerate(counts):
                pad[b, :c] = h[o:o + c] + self.pos(pos[:c])
                mask[b, :c] = False
                o += c
            z = self.enc(pad, src_key_padding_mask=mask)
            ctx = torch.cat([z[b, :c] for b, c in enumerate(counts)], 0)
            w = torch.as_tensor(word_of_phone, device=h.device, dtype=torch.long)
            s = ctx.new_zeros((n_words, self.d)).index_add(0, w, ctx)
            n = ctx.new_zeros(n_words).index_add(0, w, ctx.new_ones(len(w))).clamp(min=1.0)
            return ctx, s / n[:, None]

    return ContextBlock


# --------------------------------------------------------------------------- #
# GOP extras (variant `ctx+gop`): the per-phone summaries of the US 11.4 recognizer, aligned to the rows of the phone table
# --------------------------------------------------------------------------- #
GOP_COLUMNS = ("gop_mean", "mismatch")


def gop_extras(meta, tables: list, fill_rows=None, max_missing: float = 0.01) -> np.ndarray:
    """(n_rows, 2) float32 [gop_mean, mismatch] for every row of the SO762 phone meta (``utt_id``, ``word_idx``, ``phone_idx``).

    ``tables`` are the per-split phone files of ``s11_phone_recognizer_run`` (utt_id, word_idx, phone_idx, outcome, gop_mean). Rows the recognizer did not
    cover, and non-finite GOP values, get the median over ``fill_rows`` (the training rows; all rows if None); a missing row is counted, not hidden.
    Raises if more than ``max_missing`` (1 %) of the rows are missing, because that means the files do not belong to this table.
    """
    import pandas as pd
    t = pd.concat(tables, ignore_index=True)
    t["utt_id"] = t["utt_id"].astype(int).astype(str)
    t["mismatch"] = t["outcome"].isin(["substitution", "deletion"]).astype(np.float32)
    key = ["utt_id", "word_idx", "phone_idx"]
    m = meta[key].copy()
    m["utt_id"] = m["utt_id"].astype(int).astype(str)
    j = m.merge(t[key + ["gop_mean", "mismatch"]].drop_duplicates(key), on=key, how="left", validate="one_to_one")
    if len(j) != len(meta):
        raise ValueError("phone rows changed during the merge")
    g, mm = j["gop_mean"].to_numpy(np.float64), j["mismatch"].to_numpy(np.float64)
    g_ok, m_ok = np.isfinite(g), np.isfinite(mm)
    if (~(g_ok & m_ok)).mean() > max_missing:
        raise ValueError(f"{(~(g_ok & m_ok)).sum()} of {len(g)} phone rows have no recognizer summary: the files do not match this table")
    ref = np.ones(len(g), bool) if fill_rows is None else np.isin(np.arange(len(g)), fill_rows)
    g_fill, m_fill = float(np.median(g[ref & g_ok])), float(np.median(mm[ref & m_ok]))
    return np.stack([np.where(g_ok, g, g_fill), np.where(m_ok, mm, m_fill)], 1).astype(np.float32)
