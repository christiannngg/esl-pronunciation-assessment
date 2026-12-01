"""US 11.7: "may have sounded like", from the pretrained CTC phoneme recognizer of US 11.4 (informational only).

The recognizer does not change any score or flag. For each canonical phone it reports whether the recognizer heard the expected phone (`match`), another one
(`substitution`, with the heard ARPAbet symbol) or none (`deletion`). The app words this as "may have sounded like", never as a fact: a recognizer trained
on native speech is wrong some of the time (docs/us91_backend.md, "Heard as").

Needs torch and transformers (already needed for the scoring model); the ~1.2 GB weights are downloaded on first use (Hugging Face cache).
"""
from __future__ import annotations

import numpy as np

from src.features import phone_recognizer as PR

MODEL = "lv60"
FRAME_S = 0.02


class HeardRecognizer:
    def __init__(self, device: str = "cpu", name: str = MODEL):
        import torch
        from src.evaluation import s11_phone_recognizer_run as RUN
        self.torch = torch
        self.proc, self.model, self.device = RUN.load_recognizer(name, device)
        _, self.id2tok, self.blank = RUN.load_vocab(name)
        self.last_forward_s = 0.0

    def heard(self, samples: np.ndarray, words: list[dict]) -> list[dict]:
        """One dict per canonical phone, in word order: ``{"outcome": match|substitution|deletion, "heard": symbol or None}``."""
        import time
        torch = self.torch
        inp = self.proc(np.asarray(samples, dtype=np.float32), sampling_rate=16000, return_tensors="pt")
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(inp.input_values.to(self.device)).logits[0].float()
        self.last_forward_s = time.perf_counter() - t0
        ids = logits.argmax(dim=-1).cpu().numpy()
        return heard_from_ids(ids, self.id2tok, self.blank, [PR.canon_base(p["phone"]) for w in words for p in w["phones"]])


def heard_from_ids(frame_ids, id2tok: dict[int, str], blank: int, canon: list[str]) -> list[dict]:
    """Greedy CTC decode, map to ARPAbet, align to the canonical phones (numpy only; unit-tested)."""
    heard, _ = PR.tokens_to_arpabet(PR.decode_ctc(frame_ids, id2tok, blank))
    al = PR.align(heard, canon)
    return [{"outcome": o, "heard": h} for o, h in zip(al["outcome"], al["heard"])]
