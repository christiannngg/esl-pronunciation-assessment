"""Demo mode (ESL_DEMO=1): replay clips with expert scores, their audio, and the merged prompt bank."""
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.serving.api import create_app
from src.serving.prompts import PromptBank
from src.serving.demo import DEMO_PROMPTS, content_named_dictionary, load_clips, merged_bank
from src.serving.settings import SERVING_DIR, Settings
from tests.serving_support import make_service, wav_bytes


def test_clips_come_from_the_replay_tables():
    clips = load_clips()
    held_out = [c for c in clips if c.kind == "held-out"]
    assert [c.prompt_id for c in held_out] == [f"h{i:02d}" for i in range(1, 13)]
    assert all(c.split == "test" for c in held_out)
    failure = [c for c in clips if c.kind == "failure example"]
    assert [(c.prompt_id, c.split) for c in failure] == [("x01", "train")]
    h12 = next(c for c in clips if c.prompt_id == "h12")
    assert h12.expert.total == 3
    assert h12.expert_words and all(len(w.phones) > 0 for w in h12.expert_words)


def test_expert_words_line_up_with_the_replay_prompts():
    bank = merged_bank(SERVING_DIR / "prompts.json")
    for clip in load_clips():
        prompt = bank.get(clip.prompt_id)
        assert [w.text for w in clip.expert_words] == [w.text for w in prompt.words]
        assert [len(w.phones) for w in clip.expert_words] == [len(w.phones) for w in prompt.words]


def test_merged_bank_keeps_the_app_prompts_first():
    bank = merged_bank(SERVING_DIR / "prompts.json", DEMO_PROMPTS)
    ids = [p.id for p in bank]
    app_ids = [p.id for p in PromptBank.from_file(SERVING_DIR / "prompts.json")]
    assert ids[: len(app_ids)] == app_ids
    assert {"h01", "h12", "x01"} <= set(ids)


def test_clashing_tokens_get_their_own_variant():
    bank = merged_bank(SERVING_DIR / "prompts.json")
    h04 = [w for w in bank.get("h04").words if w.text == "the"]
    assert h04 and h04[0].token != "the__0" and h04[0].phones == ("DH", "IY0")
    app_the = [w for p in PromptBank.from_file(SERVING_DIR / "prompts.json") for w in p.words if w.token == "the__0"]
    assert all(w.phones == ("DH", "AH0") for w in app_the)


def test_dictionary_name_depends_on_content(tmp_path):
    class Stub:
        _dictionary = None

    small, big = Stub(), Stub()
    content_named_dictionary(small, PromptBank.from_file(SERVING_DIR / "prompts.json"), tmp_path)
    content_named_dictionary(big, merged_bank(SERVING_DIR / "prompts.json"), tmp_path)
    assert small._dictionary.name != big._dictionary.name
    assert small._dictionary.name != "prompts.dict"
    assert big._dictionary.read_text().count("\n") > small._dictionary.read_text().count("\n")


@pytest.fixture
def demo_client(tmp_path, monkeypatch):
    audio_dir = tmp_path / "processed" / "audio" / "so762"
    audio_dir.mkdir(parents=True)
    (audio_dir / "096470023.wav").write_bytes(wav_bytes(np.zeros(16000, dtype=np.float32)))
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    settings = replace(Settings(), demo=True)
    with TestClient(create_app(service=make_service(settings=settings), settings=settings)) as client:
        yield client


def test_demo_routes_list_clips_and_serve_audio(demo_client):
    clips = demo_client.get("/demo/clips").json()
    assert len(clips) == 13
    assert set(clips[0]) == {"prompt_id", "utt_id", "kind", "split", "age_group", "expert", "expert_words"}
    response = demo_client.get("/demo/clips/h12/audio")
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content[:4] == b"RIFF"


def test_unknown_or_missing_clip_is_a_404_with_an_error_body(demo_client):
    assert demo_client.get("/demo/clips/../../etc/audio").status_code == 404
    unknown = demo_client.get("/demo/clips/nope/audio")
    assert unknown.status_code == 404 and unknown.json()["error"] == "unknown_clip"
    missing = demo_client.get("/demo/clips/h01/audio")
    assert missing.status_code == 404 and missing.json()["error"] == "clip_audio_missing"


def test_demo_routes_are_off_by_default():
    settings = Settings()
    with TestClient(create_app(service=make_service(settings=settings), settings=settings)) as client:
        assert client.get("/demo/clips").status_code == 404


def test_esl_demo_env_turns_it_on(monkeypatch):
    monkeypatch.setenv("ESL_DEMO", "1")
    assert Settings.from_env().demo is True
