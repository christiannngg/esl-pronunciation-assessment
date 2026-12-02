"""
Demo mode for the final video (``ESL_DEMO=1``).

It lets the front end replay the 12 held-out recordings of US 9.2 Check 1 (and the labelled alignment-failure clip) through the
normal ``POST /assess`` path, and show the experts' scores next to the model's:

* the prompt bank is the normal 16 sentences plus the replay sentences (``serving/work_replay/prompts.json``: h01-h12, x01);
* ``GET /demo/clips`` lists the clips with their expert scores, read from the committed replay tables in ``results/tables/serving``;
* ``GET /demo/clips/{prompt_id}/audio`` returns the clip's 16 kHz WAV from ``$DATA_ROOT/processed/audio/so762`` (never shipped in the zip).

Nothing here scores anything: the scores still come from ``POST /assess``. The clips are the ones chosen by the fixed rule in
``docs/us92_no_participants.md`` (12 evenly spaced test ids, chosen before the model was run); ``x01`` is a training-split utterance and is
marked as such.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

from src.serving.prompts import PromptBank
from src.serving.schemas import DemoClip, DemoWord, ErrorBody, SentenceScores
from src.serving.settings import REPO_ROOT, SERVING_DIR, Settings

DEMO_PROMPTS = SERVING_DIR / "work_replay" / "prompts.json"
TABLES = REPO_ROOT / "results" / "tables" / "serving"
SOURCES = (("heldout_replay", "held-out"), ("heldout_failure_example", "failure example"))


def merged_bank(main: Path, extra: Path = DEMO_PROMPTS) -> PromptBank:
    """The app's prompts followed by the replay prompts (ids must not collide; PromptBank checks).

    The two banks were built separately, so the same dictionary token can carry different phones (``the__0`` is DH AH0 in the app bank and
    DH IY0 in h04). A replay word whose token clashes gets the next free variant number (``the__1``, ...), which keeps one pronunciation per
    token in the MFA dictionary and leaves the app bank untouched.
    """
    main_records, extra_records = json.loads(Path(main).read_text()), json.loads(Path(extra).read_text())
    phones_of = {w["token"]: tuple(w["phones"]) for r in main_records for w in r["words"]}
    for record in extra_records:
        for word in record["words"]:
            token, phones = word["token"], tuple(word["phones"])
            if phones_of.get(token, phones) != phones:
                base, k = token.rsplit("__", 1)[0], 0
                while phones_of.get(f"{base}__{k}", phones) != phones:
                    k += 1
                token = word["token"] = f"{base}__{k}"
            phones_of[token] = phones
    return PromptBank([PromptBank._parse_prompt(record) for record in main_records + extra_records])


def content_named_dictionary(aligner, bank: PromptBank, work_dir: Path) -> None:
    """Give the aligner a dictionary file named after its content.

    MFA caches a dictionary by file stem, so a bank with more words than the cached ``prompts.dict`` would reuse the old one and fail
    (found in US 9.2; see ``heldout_replay.replay_aligner``).
    """
    text = "\n".join(bank.dictionary_lines()) + "\n"
    aligner._dictionary = Path(work_dir) / f"demo_{hashlib.sha1(text.encode()).hexdigest()[:10]}.dict"
    aligner._dictionary.write_text(text)


def _num(value) -> float | None:
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)


def load_clips(tables: Path = TABLES) -> list[DemoClip]:
    clips: list[DemoClip] = []
    for prefix, kind in SOURCES:
        sent_path, words_path = tables / f"{prefix}.csv", tables / f"{prefix}_words.csv"
        if not sent_path.is_file() or not words_path.is_file():
            continue
        sent = pd.read_csv(sent_path, dtype={"utt_id": str, "speaker": str})
        words = pd.read_csv(words_path, dtype={"utt_id": str})
        for row in sent.sort_values("prompt_id").itertuples():
            rows = words[words.utt_id == row.utt_id].sort_values(["word_idx", "phone_idx"])
            expert_words = [
                DemoWord(text=str(group.word.iloc[0]), accuracy=_num(group.expert_word_accuracy.iloc[0]),
                         phones=[_num(v) for v in group.expert_phone_score])
                for _, group in rows.groupby("word_idx", sort=True)
            ]
            clips.append(DemoClip(
                prompt_id=row.prompt_id, utt_id=row.utt_id, kind=kind, split=str(row.split), age_group=str(row.age_group),
                expert=SentenceScores(accuracy=row.expert_accuracy, fluency=row.expert_fluency, prosodic=row.expert_prosodic, total=row.expert_total),
                expert_words=expert_words,
            ))
    return clips


def audio_root() -> Path:
    from src.utils.paths import get_data_root

    return get_data_root() / "processed" / "audio" / "so762"


def add_demo_routes(app: FastAPI, clips: list[DemoClip] | None = None) -> None:
    clips = load_clips() if clips is None else clips
    by_id = {clip.prompt_id: clip for clip in clips}

    @app.get("/demo/clips", response_model=list[DemoClip])
    def list_clips() -> list[DemoClip]:
        return clips

    @app.get("/demo/clips/{prompt_id}/audio", response_model=None)
    def clip_audio(prompt_id: str):
        clip = by_id.get(prompt_id)
        if clip is None:
            return JSONResponse(status_code=404, content=ErrorBody(error="unknown_clip", message=f"Unknown demo clip '{prompt_id}'.").model_dump())
        path = audio_root() / f"{clip.utt_id}.wav"
        if not path.is_file():
            return JSONResponse(status_code=404, content=ErrorBody(
                error="clip_audio_missing", message=f"The audio for {prompt_id} is not on this machine ({path.name}); set DATA_ROOT to the dataset folder.").model_dump())
        return FileResponse(path, media_type="audio/wav", filename=f"{prompt_id}.wav")


def demo_enabled(settings: Settings) -> bool:
    return settings.demo
