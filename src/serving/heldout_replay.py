"""
US 9.2, Check 1 (see docs/us92_no_participants.md): replay held-out SpeechOcean762 test recordings through the real backend.

    python -m src.serving.heldout_replay select     # writes the list + prompt bank; needs only pandas (no model, no MFA)
    python -m src.serving.heldout_replay run        # scores them through POST /assess; needs the serving environment (torch, MFA, fastapi, httpx)
    python -m src.serving.heldout_replay run --failure-example   # the labelled alignment-failure clip, reported separately

The selection rule is fixed in the document before anything is run: eligible = official test split, alignment status ok, duration within the
app limits; sorted utterance ids; 12 positions numpy.linspace(0, N-1, 12).astype(int). Nothing about the model or the expert scores is used.
"""
from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np
import pandas as pd

from src.serving.settings import REPO_ROOT, SERVING_DIR, Settings

N_SAMPLE = 12
FAILURE_UTT = "096490020"                    # live alignment shifted by 0.6-1.0 s (docs/us91_iter1_results.md); a TRAIN-split utterance
MIN_S, MAX_S = Settings.min_duration_s, Settings.max_duration_s
OUT = REPO_ROOT / "results" / "tables" / "serving"
REPLAY_DIR = SERVING_DIR / "work_replay"
PROMPTS_PATH = REPLAY_DIR / "prompts.json"


def data_root() -> Path:
    from src.utils.paths import get_data_root
    return get_data_root()


def load_tables(root: Path | None = None) -> dict[str, pd.DataFrame]:
    root = root or data_root()
    proc = root / "processed"
    t = {"sent": pd.read_csv(proc / "features/tables/so762_sentence_meta.csv.gz", dtype={"utt_id": str}),
         "words": pd.read_csv(proc / "alignments/so762_words.csv.gz", dtype={"utt_id": str}),
         "phones": pd.read_csv(proc / "alignments/so762_phones.csv.gz", dtype={"utt_id": str}),
         "status": pd.read_csv(proc / "alignments/so762_alignment_status.csv", dtype={"utt_id": str})}
    t["audio_dir"] = proc / "audio" / "so762"
    return t


def wav_duration(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def eligible(t: dict) -> pd.DataFrame:
    """Test-split utterances with a usable alignment and a duration the app accepts, sorted by utterance id."""
    s = t["sent"][t["sent"].split == "test"].merge(t["status"], on="utt_id")
    s = s[s.status == "ok"].sort_values("utt_id").reset_index(drop=True)
    s["duration_s"] = [wav_duration(t["audio_dir"] / f"{u}.wav") for u in s.utt_id]
    return s[(s.duration_s >= MIN_S) & (s.duration_s <= MAX_S)].reset_index(drop=True)


def select(elig: pd.DataFrame, n: int = N_SAMPLE) -> pd.DataFrame:
    """The pre-declared rule: evenly spaced positions over the sorted eligible ids."""
    pos = np.linspace(0, len(elig) - 1, n).astype(int)
    return elig.iloc[pos].reset_index(drop=True)


def prompt_words(utt: str, t: dict) -> list[tuple[str, tuple[str, ...]]]:
    """(word text, canonical phones with stress digits) in order, as the prompt bank stores them."""
    W = t["words"][t["words"].utt_id == utt].sort_values("word_idx")
    P = t["phones"][t["phones"].utt_id == utt]
    out = []
    for w in W.itertuples():
        ph = P[P.word_idx == w.word_idx].sort_values("phone_idx")
        out.append((str(w.word).lower(), tuple(str(r.mfa_phone) for r in ph.itertuples())))      # mfa_phone = the stress-marked label the aligner uses
    return out


def build_prompts(utts: list[str], t: dict, id_prefix: str = "h") -> list[dict]:
    """Prompt-bank records for the chosen utterances. A word with two different pronunciations gets two tokens (word__0, word__1)."""
    variants: dict[str, list[tuple[str, ...]]] = {}
    records = []
    for i, utt in enumerate(utts, 1):
        words = []
        for text, phones in prompt_words(utt, t):
            seen = variants.setdefault(text, [])
            if phones not in seen:
                seen.append(phones)
            words.append({"text": text, "token": f"{text}__{seen.index(phones)}", "phones": list(phones)})
        sentence = " ".join(w["text"] for w in words)
        records.append({"id": f"{id_prefix}{i:02d}", "text": sentence[0].upper() + sentence[1:] + ".", "source": f"SO762 utt {utt}",
                        "so762_split": str(t["sent"].set_index("utt_id").loc[utt, "split"]), "words": words})
    return records


def write_selection(t: dict) -> pd.DataFrame:
    chosen = select(eligible(t))
    chosen = chosen.rename(columns={"y_accuracy": "expert_accuracy", "y_fluency": "expert_fluency", "y_prosodic": "expert_prosodic", "y_total": "expert_total"})
    chosen["prompt_id"] = [f"h{i:02d}" for i in range(1, len(chosen) + 1)]
    OUT.mkdir(parents=True, exist_ok=True)
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["prompt_id", "utt_id", "speaker", "age_group", "gender", "duration_s", "expert_accuracy", "expert_fluency", "expert_prosodic", "expert_total"]
    chosen[cols].to_csv(OUT / "heldout_selection.csv", index=False)
    records = build_prompts(chosen.utt_id.tolist(), t)
    fail = build_prompts([FAILURE_UTT], t, id_prefix="x")
    PROMPTS_PATH.write_text(json.dumps(records + fail, indent=1))
    return chosen[cols]


# --------------------------------------------------------------------------- #
# scoring through the real backend
# --------------------------------------------------------------------------- #
def expert_words(utt: str, t: dict) -> pd.DataFrame:
    W = t["words"][t["words"].utt_id == utt].sort_values("word_idx")
    return W[["word_idx", "word", "word_accuracy"]].rename(columns={"word_accuracy": "expert_word_accuracy"})


def expert_phones(utt: str, t: dict) -> pd.DataFrame:
    P = t["phones"][t["phones"].utt_id == utt].sort_values(["word_idx", "phone_idx"])
    return P[["word_idx", "phone_idx", "phone", "phone_score"]].rename(columns={"phone_score": "expert_phone_score"})


def score_one(client, utt: str, prompt_id: str, t: dict) -> tuple[dict, list[dict]]:
    """POST one recording; returns (sentence-level row, word/phone rows). An app error becomes a row with the error text, never a retry."""
    payload = (t["audio_dir"] / f"{utt}.wav").read_bytes()
    r = client.post("/assess", files={"audio": (f"{utt}.wav", payload, "audio/wav")}, data={"prompt_id": prompt_id})
    row = {"utt_id": utt, "prompt_id": prompt_id, "http_status": r.status_code}
    if r.status_code != 200:
        row.update(error=r.json().get("error"), message=r.json().get("message"))
        return row, []
    a = r.json()
    row.update(model_accuracy=a["sentence"]["accuracy"], model_fluency=a["sentence"]["fluency"], model_prosodic=a["sentence"]["prosodic"],
               model_total=a["sentence"]["total"], duration_s=a["duration_s"], warnings=";".join(a["warnings"]), align_s=a["timings"]["align_s"],
               score_s=a["timings"]["score_s"], decode_s=a["timings"]["decode_s"])
    ew, ep = expert_words(utt, t).set_index("word_idx"), expert_phones(utt, t)
    rows = []
    for wi, w in enumerate(a["words"]):
        for pi, p in enumerate(w["phones"]):
            e = ep[(ep.word_idx == wi) & (ep.phone_idx == pi)]
            rows.append({"utt_id": utt, "word_idx": wi, "word": w["text"], "model_word_accuracy": w["accuracy"],
                         "expert_word_accuracy": float(ew.loc[wi, "expert_word_accuracy"]) if wi in ew.index else np.nan, "phone_idx": pi, "phone": p["phone"],
                         "model_phone_score": p["score"], "mispron_probability": p["mispronunciation_probability"], "flagged": bool(p["flagged"]),
                         "expert_phone_score": float(e.expert_phone_score.iloc[0]) if len(e) else np.nan})
    return row, rows


def pearson(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else float("nan")


def summarize(sent: pd.DataFrame, words: pd.DataFrame) -> pd.DataFrame:
    """The measures declared in the document, descriptive only."""
    ok = sent[sent.http_status == 200]
    rows = [("recordings", len(sent)), ("scored", len(ok)), ("errors", len(sent) - len(ok))]
    if ok.empty:                                          # every recording failed: report the counts only
        return pd.DataFrame(rows, columns=["statistic", "value"])
    for k in ("accuracy", "fluency", "prosodic", "total"):
        d = ok[f"model_{k}"] - ok[f"expert_{k}"]
        rows += [(f"sentence_{k}_mae", float(d.abs().mean())), (f"sentence_{k}_bias", float(d.mean())), (f"sentence_{k}_pearson", pearson(ok[f"model_{k}"], ok[f"expert_{k}"]))]
    w = words.drop_duplicates(["utt_id", "word_idx"]).dropna(subset=["expert_word_accuracy"])
    rows += [("words", len(w)), ("word_accuracy_mae", float((w.model_word_accuracy - w.expert_word_accuracy).abs().mean())),
             ("word_accuracy_pearson", pearson(w.model_word_accuracy, w.expert_word_accuracy))]
    p = words.dropna(subset=["expert_phone_score"])
    exp, flag = (p.expert_phone_score < 1.0), p.flagged
    rows += [("phones", len(p)), ("expert_mispronounced_phones", int(exp.sum())), ("flagged_phones", int(flag.sum())),
             ("flag_true_positive", int((exp & flag).sum())), ("flag_false_positive", int((~exp & flag).sum())), ("flag_false_negative", int((exp & ~flag).sum()))]
    return pd.DataFrame(rows, columns=["statistic", "value"])


def replay_aligner(bank, settings):
    """MfaAligner whose dictionary file name depends on its content.

    MFA caches a dictionary by its file stem. The app writes ``prompts.dict`` for its 16-prompt bank, so a second bank with a different
    ``prompts.dict`` reuses the cached one, every token is unknown and the TextGrid has the wrong number of words (found 2026-11-27: all 12 replay
    recordings failed with "word_count n != m"). A name derived from the content avoids that.
    """
    import hashlib

    from src.serving.mfa_runner import MfaAligner

    aligner = MfaAligner(bank, settings)
    text = "\n".join(bank.dictionary_lines()) + "\n"
    aligner._dictionary = settings.work_dir / f"replay_{hashlib.sha1(text.encode()).hexdigest()[:10]}.dict"
    aligner._dictionary.write_text(text)
    return aligner


def run(failure_example: bool = False) -> None:
    from fastapi.testclient import TestClient

    from src.serving.api import create_app
    from dataclasses import replace

    from src.serving.assessment import AssessmentService
    from src.serving.guard import SentenceFitGuard
    from src.serving.audio import AudioPreparer
    from src.serving.model import PronunciationModel
    from src.serving.prompts import PromptBank

    t = load_tables()
    settings = replace(Settings.from_env(), prompts=PROMPTS_PATH, work_dir=REPLAY_DIR / "mfa")
    if failure_example:
        todo, tag = [(FAILURE_UTT, "x01")], "failure_example"
    else:
        sel = pd.read_csv(OUT / "heldout_selection.csv", dtype={"utt_id": str})
        todo, tag = list(zip(sel.utt_id, sel.prompt_id)), "replay"
    expert = t["sent"].set_index("utt_id")
    bank = PromptBank.from_file(settings.prompts)
    model = PronunciationModel(settings.checkpoint, settings.stats, settings.device)
    service = AssessmentService(bank=bank, audio=AudioPreparer(settings), aligner=replay_aligner(bank, settings), scorer=model,
                                model_label=f"MT-GN15 ({settings.checkpoint.stem}), replay bank", guard=SentenceFitGuard())
    with TestClient(create_app(service=service, settings=settings)) as client:
        sent_rows, word_rows = [], []
        for utt, pid in sorted(todo):
            row, wr = score_one(client, utt, pid, t)
            row.update(speaker=expert.loc[utt, "speaker"], age_group=expert.loc[utt, "age_group"], split=expert.loc[utt, "split"],
                       expert_accuracy=expert.loc[utt, "y_accuracy"], expert_fluency=expert.loc[utt, "y_fluency"], expert_prosodic=expert.loc[utt, "y_prosodic"],
                       expert_total=expert.loc[utt, "y_total"])
            sent_rows.append(row)
            word_rows += wr
            print(f"{utt} ({pid}): HTTP {row['http_status']}", {k: row.get(k) for k in ("model_total", "expert_total", "warnings", "error")})
    sent, words = pd.DataFrame(sent_rows), pd.DataFrame(word_rows)
    prefix = "heldout_replay" if tag == "replay" else "heldout_failure_example"
    sent.to_csv(OUT / f"{prefix}.csv", index=False)
    words.to_csv(OUT / f"{prefix}_words.csv", index=False)
    if tag == "replay":
        summarize(sent, words).to_csv(OUT / "heldout_replay_summary.csv", index=False)
    print(f"wrote {OUT / (prefix + '.csv')}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["select", "run"])
    ap.add_argument("--failure-example", action="store_true")
    a = ap.parse_args(argv)
    if a.step == "select":
        sel = write_selection(load_tables())
        print(sel.to_string(index=False))
        print(f"wrote {OUT / 'heldout_selection.csv'} and {PROMPTS_PATH}")
    else:
        run(a.failure_example)


if __name__ == "__main__":
    main()
