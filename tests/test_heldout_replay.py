"""Check 1 (docs/us92_no_participants.md): the selection rule, the prompt builder and the summary, on synthetic tables (no data, no model)."""
import numpy as np
import pandas as pd

from src.serving import heldout_replay as H


def _tables(tmp_path, n=40, durations=None):
    ids = [f"{i:09d}" for i in range(n)]
    sent = pd.DataFrame({"utt_id": ids, "y_accuracy": 8, "y_fluency": 8, "y_prosodic": 8, "y_total": 8, "speaker": 1, "split": ["test"] * n, "gender": "f", "age_group": "adult"})
    sent.loc[:2, "split"] = "train"                                      # train utterances must never be eligible
    status = pd.DataFrame({"utt_id": ids, "status": "ok"})
    status.loc[3, "status"] = "failed"
    import wave
    for i, u in enumerate(ids):
        d = (durations or {}).get(u, 2.0)
        with wave.open(str(tmp_path / f"{u}.wav"), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000), w.writeframes(b"\x00\x00" * int(16000 * d))
    return {"sent": sent, "status": status, "audio_dir": tmp_path}


def test_eligibility_rules(tmp_path):
    t = _tables(tmp_path, durations={"000000010": 0.5, "000000011": 25.0})
    e = H.eligible(t)
    assert not set(e.utt_id) & {"000000000", "000000001", "000000002"}      # train split
    assert "000000003" not in set(e.utt_id)                                 # alignment failed
    assert not set(e.utt_id) & {"000000010", "000000011"}                   # outside the app's duration limits
    assert list(e.utt_id) == sorted(e.utt_id)


def test_selection_is_the_declared_rule(tmp_path):
    e = H.eligible(_tables(tmp_path))
    s = H.select(e)
    assert len(s) == H.N_SAMPLE
    assert list(s.utt_id) == list(e.utt_id.iloc[np.linspace(0, len(e) - 1, 12).astype(int)])
    assert s.utt_id.iloc[0] == e.utt_id.iloc[0] and s.utt_id.iloc[-1] == e.utt_id.iloc[-1]
    assert H.select(e).equals(s)                                            # deterministic, no randomness


def _prompt_tables():
    words = pd.DataFrame({"utt_id": ["a", "a", "b", "b"], "word_idx": [0, 1, 0, 1], "word": ["TO", "GO", "TO", "SEE"], "word_accuracy": 10})
    phones = pd.DataFrame({"utt_id": ["a"] * 4 + ["b"] * 4, "word_idx": [0, 0, 1, 1, 0, 0, 1, 1], "phone_idx": [0, 1, 0, 1] * 2,
                           "mfa_phone": ["T", "UW0", "G", "OW0", "T", "AH0", "S", "IY0"], "phone": "x", "phone_score": 2.0})
    sent = pd.DataFrame({"utt_id": ["a", "b"], "split": ["test", "test"]})
    return {"words": words, "phones": phones, "sent": sent}


def test_prompt_builder_gives_distinct_tokens_to_different_pronunciations():
    recs = H.build_prompts(["a", "b"], _prompt_tables())
    to = [w for r in recs for w in r["words"] if w["text"] == "to"]
    assert {w["token"] for w in to} == {"to__0", "to__1"} and to[0]["phones"] != to[1]["phones"]
    assert recs[0]["text"] == "To go." and recs[0]["id"] == "h01" and recs[1]["so762_split"] == "test"


def test_summary_counts():
    sent = pd.DataFrame({"http_status": [200, 200, 500], "model_accuracy": [8, 6, np.nan], "expert_accuracy": [9, 6, 5], "model_fluency": [8, 6, np.nan],
                         "expert_fluency": [9, 6, 5], "model_prosodic": [8, 6, np.nan], "expert_prosodic": [9, 6, 5], "model_total": [8, 6, np.nan], "expert_total": [9, 6, 5]})
    words = pd.DataFrame({"utt_id": ["a"] * 4, "word_idx": [0, 0, 1, 1], "model_word_accuracy": [9, 9, 3, 3], "expert_word_accuracy": [10, 10, 4, 4],
                          "expert_phone_score": [2.0, 0.0, 0.0, 2.0], "flagged": [False, True, False, True]})
    s = H.summarize(sent, words).set_index("statistic").value
    assert s["recordings"] == 3 and s["scored"] == 2 and s["errors"] == 1
    assert s["sentence_accuracy_mae"] == 0.5 and s["word_accuracy_mae"] == 1.0
    assert (s["flag_true_positive"], s["flag_false_positive"], s["flag_false_negative"]) == (1, 1, 1)


def test_summary_when_every_recording_failed():
    sent = pd.DataFrame({"http_status": [422, 422], "error": ["alignment_failed"] * 2})
    s = H.summarize(sent, pd.DataFrame()).set_index("statistic").value
    assert (s["recordings"], s["scored"], s["errors"]) == (2, 0, 2)
