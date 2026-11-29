"""US 11.2: the decision rule (phone threshold, word bands) is selectable, reproducible and reported with every assessment."""
import json

import pytest
from fastapi.testclient import TestClient

from src.serving.api import create_app
from src.serving.assessment import AssessmentService
from src.serving.audio import AudioPreparer
from src.serving.decision import REPO, load_decision
from src.serving.prompts import PromptBank
from src.serving.schemas import Decision
from src.serving.settings import Settings
from tests.serving_support import FakeAligner, FakeScorer, fixed_decoder, noise

STATS = json.loads((REPO / "serving" / "stats.json").read_text())
SELECTED = json.loads((REPO / "results" / "tables" / "s11" / "us112_decision.json").read_text())


def test_v1_is_the_sprint_9_rule():
    d = load_decision(STATS, "v1")
    assert (d.rule, d.phone_threshold, d.practice_below, d.clear_from) == ("v1", 0.5, 5.0, 8.0)


def test_s11_is_the_selected_rule_and_stats_json_matches_the_analysis_file():
    d = load_decision(STATS, "s11")
    assert d.rule == "s11"
    assert d.phone_threshold == SELECTED["phone_flag"]["threshold"] == STATS["decision_s11"]["phone_flag"]["threshold"]
    assert (d.practice_below, d.clear_from) == (SELECTED["word_band"]["practice_below"], SELECTED["word_band"]["clear_from"])
    assert 0.0 < d.phone_threshold < 0.5 and d.practice_below < d.clear_from


def test_the_old_rule_keeps_its_stats_json_entry():
    assert STATS["heads"]["phone_mispron_t1.0"]["decision"]["positive_threshold"] == 0.5


def test_unknown_rule_and_missing_entry_are_refused():
    with pytest.raises(ValueError):
        load_decision(STATS, "v2")
    with pytest.raises(KeyError, match="decision_s11"):
        load_decision({k: v for k, v in STATS.items() if k != "decision_s11"}, "s11")


def test_settings_default_and_environment_override(monkeypatch):
    monkeypatch.delenv("ESL_DECISION", raising=False)
    assert Settings.from_env().decision == "s11"
    monkeypatch.setenv("ESL_DECISION", "v1")
    assert Settings.from_env().decision == "v1"
    monkeypatch.setenv("ESL_DECISION", "nope")
    with pytest.raises(ValueError):
        Settings.from_env()


def _service(decision):
    settings = Settings()
    return AssessmentService(PromptBank.from_file(settings.prompts), AudioPreparer(settings, fixed_decoder(noise(2.0))), FakeAligner(), FakeScorer(), "fake-model", decision=decision)


def test_the_assessment_reports_the_rule_it_was_produced_with():
    chosen = Decision(rule="s11", phone_threshold=0.075, practice_below=9.6, clear_from=9.65)
    with TestClient(create_app(service=_service(chosen), settings=Settings())) as client:
        body = client.post("/assess", files={"audio": ("r.webm", b"audio", "audio/webm")}, data={"prompt_id": "p01"}).json()
    assert body["decision"] == {"rule": "s11", "phone_threshold": 0.075, "practice_below": 9.6, "clear_from": 9.65}


def test_without_a_rule_the_field_is_null_and_the_client_falls_back_to_the_old_one():
    with TestClient(create_app(service=_service(None), settings=Settings())) as client:
        body = client.post("/assess", files={"audio": ("r.webm", b"audio", "audio/webm")}, data={"prompt_id": "p01"}).json()
    assert body["decision"] is None


def test_phone_flag_is_strictly_above_the_threshold_and_the_two_rules_differ_on_the_replay_case():
    from src.serving.decision import phone_flag

    d = load_decision(STATS, "s11")
    assert phone_flag(d.phone_threshold, d) is False and phone_flag(d.phone_threshold + 1e-6, d) is True
    assert phone_flag(0.2, load_decision(STATS, "v1")) is False and phone_flag(0.2, d) is True
