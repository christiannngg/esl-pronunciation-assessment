"""Sprint 11 / US 11.4: run a pretrained CTC phoneme recognizer over SpeechOcean762 and write one row per canonical phone.

    python -m src.evaluation.s11_phone_recognizer_run so762 --split val  --model lv60     # 19 validation speakers
    python -m src.evaluation.s11_phone_recognizer_run so762 --split test --model lv60     # 125 test speakers (touched once per system, like every test evaluation)
    python -m src.evaluation.s11_phone_recognizer_run so762 --split train --model lv60    # US 11.5 `ctxgop`: the same summaries for the training speakers (no labels are used)
    python -m src.evaluation.s11_phone_recognizer_run coverage --model lv60               # which recognizer tokens map to ARPAbet (no audio needed)

Needs torch, transformers and soundfile (the Mac environment or the lab). Models (Apache-2.0, fine-tuned on multilingual Common Voice):
    lv60  = facebook/wav2vec2-lv-60-espeak-cv-ft          xlsr = facebook/wav2vec2-xlsr-53-espeak-cv-ft
The first model is `lv60`; `xlsr` is only run if `lv60` fails its checks (see the plan: one recognizer, chosen before any score was seen).

Output, under results/analysis/s11/us114/:
    <model>__so762_<split>__phones.csv.gz   utt_id, word_idx, phone_idx, speaker, canon, outcome, heard, gop_mean, gop_max, n_frames
    <model>__so762_<split>__utts.csv        utt_id, speaker, n_canon, n_heard, n_unk, distance, per, insertions
    <model>__coverage.json                  token coverage of the vocabulary (tokens mapped / unmapped, unreachable ARPAbet phones)
The audio is read from data/raw (never copied), posteriors are not stored (only the per-phone summaries), and utt_id is the unpadded integer string.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import phone_recognizer as PR

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "analysis" / "s11" / "us114"
MODELS = {"lv60": "facebook/wav2vec2-lv-60-espeak-cv-ft", "xlsr": "facebook/wav2vec2-xlsr-53-espeak-cv-ft"}
SPLITS = REPO / "data" / "splits"
ALIGN = REPO / "data" / "processed" / "alignments" / "so762_phones.csv.gz"
FRAME_S = 0.02            # wav2vec2: 320 samples at 16 kHz


def utt_key(x) -> str:
    return str(int(x))


def load_vocab(name: str) -> tuple[dict, dict, int]:
    """token -> id, id -> token and the CTC blank id, read from the model's vocab.json.

    The Hugging Face processor is not used: its phoneme tokenizer needs the `phonemizer` library (and espeak) even though decoding ids does not.
    The published vocab.json lists one token twice (ũ at ids 191 and 374); a JSON parser keeps the later id, so id 191 is mapped to <unk> explicitly.
    """
    from huggingface_hub import hf_hub_download
    vocab = json.loads(Path(hf_hub_download(MODELS[name], "vocab.json")).read_text(encoding="utf-8"))
    id2tok = {i: t for t, i in vocab.items()}
    for i in range(max(vocab.values()) + 1):
        id2tok.setdefault(i, PR.UNK)
    return vocab, id2tok, vocab["<pad>"]


def pick_device(requested: str | None = None) -> str:
    """cuda when there is one, otherwise cpu. Apple's mps backend is never picked automatically (a segmentation fault was seen with it on 2026-11-29); pass --device mps to try it."""
    import torch
    return requested or ("cuda" if torch.cuda.is_available() else "cpu")


def load_recognizer(name: str, device: str | None = None):
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    fe = Wav2Vec2FeatureExtractor.from_pretrained(MODELS[name])
    model = Wav2Vec2ForCTC.from_pretrained(MODELS[name]).eval()
    device = pick_device(device)
    return fe, model.to(device), device


def coverage(name: str, out: Path = OUT) -> dict:
    vocab, _, blank = load_vocab(name)
    cov = PR.vocab_coverage(vocab) | {"model": MODELS[name], "blank": "<pad>", "blank_id": blank}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}__coverage.json").write_text(json.dumps(cov, ensure_ascii=False, indent=1))
    print(f"[us114] {name}: {len(cov['mapped'])} of {cov['n_tokens']} tokens map to ARPAbet; unreachable ARPAbet phones: {cov['unreachable_arpabet']}")
    return cov


def so762_utterances(split: str) -> pd.DataFrame:
    from src.data.loaders import load_so762
    spk = set((SPLITS / f"so762_{split}_speakers.txt").read_text().split())
    u = load_so762(with_audio_info=False).utts
    u = u[u.speaker.isin(spk)].copy()
    u["key"] = u.utt_id.map(utt_key)
    return u.sort_values("key").reset_index(drop=True)


def run_so762(name: str, split: str, limit: int | None = None, out: Path = OUT, force: bool = False, device: str | None = None) -> None:
    import soundfile as sf
    import torch
    proc, model, device = load_recognizer(name, device)
    tok2id, id2tok, blank = load_vocab(name)
    ids_of = PR.phone_token_ids(tok2id)
    ali = pd.read_csv(ALIGN)
    ali["key"] = ali.utt_id.map(utt_key)
    ali = ali.sort_values(["key", "word_idx", "phone_idx"]).reset_index(drop=True)
    utts = so762_utterances(split)
    if limit:
        utts = utts.head(limit)
    by_utt = {k: g for k, g in ali.groupby("key")}
    phone_rows, utt_rows = [], []
    if split == "test" and limit:
        raise SystemExit("--limit is for the validation split only: the test split is run whole, once.")
    dst = out / f"{name}__so762_{split}__phones.csv.gz"
    if split == "test" and dst.exists() and not force:
        raise SystemExit(f"{dst} exists: the test split is run once per recognizer. Delete the file deliberately (or pass --force) to repeat.")
    for n, (_, u) in enumerate(utts.iterrows(), 1):
        g = by_utt.get(u.key)
        if g is None:
            continue
        wp = Path(u.wav_path)
        if not wp.exists():                                    # the lab scratch copy holds only data/processed/audio (the same 16 kHz files, 9-digit names)
            from src.features import ssl_embeddings as se
            wp = se.audio_path("so762", str(u.utt_id))
        wav, sr = sf.read(wp, dtype="float32")
        assert sr == 16000, f"{u.key}: {sr} Hz"
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        inp = proc(wav, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            logits = model(inp.input_values.to(device)).logits[0].float()
        post = torch.softmax(logits, dim=-1).cpu().numpy()
        tokens = PR.decode_ctc(post.argmax(axis=1), id2tok, blank)
        heard, n_unk = PR.tokens_to_arpabet(tokens)
        canon = [PR.canon_base(p) for p in g.phone]
        al = PR.align(heard, canon)
        for (idx, row), outcome, hrd in zip(g.iterrows(), al["outcome"], al["heard"]):
            ph = PR.canon_base(row.phone)
            s = PR.gop(post, ids_of.get(ph, []), float(row.start), float(row.end), blank, FRAME_S)
            phone_rows.append({"utt_id": u.key, "word_idx": int(row.word_idx), "phone_idx": int(row.phone_idx), "speaker": u.speaker, "canon": ph,
                               "outcome": outcome, "heard": hrd, **s})
        utt_rows.append({"utt_id": u.key, "speaker": u.speaker, "n_canon": len(canon), "n_heard": len(heard), "n_unk": n_unk,
                         "distance": al["distance"], "per": PR.per(heard, canon), "insertions": int(sum(al["insertions"]))})
        if n % 100 == 0:
            print(f"[us114] {name} {split}: {n}/{len(utts)} utterances", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(phone_rows).to_csv(out / f"{name}__so762_{split}__phones.csv.gz", index=False)
    pd.DataFrame(utt_rows).to_csv(out / f"{name}__so762_{split}__utts.csv", index=False)
    print(f"[us114] wrote {len(phone_rows)} phones, {len(utt_rows)} utterances for {name} / {split} on {device}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("so762"); a.add_argument("--split", choices=["train", "val", "test"], required=True); a.add_argument("--model", choices=list(MODELS), default="lv60"); a.add_argument("--limit", type=int); a.add_argument("--force", action="store_true"); a.add_argument("--device", choices=["cpu", "cuda", "mps"])
    c = sub.add_parser("coverage"); c.add_argument("--model", choices=list(MODELS), default="lv60")
    args = ap.parse_args(argv)
    if args.cmd == "coverage":
        coverage(args.model)
    else:
        run_so762(args.model, args.split, args.limit, force=args.force, device=args.device)


if __name__ == "__main__":
    main()
