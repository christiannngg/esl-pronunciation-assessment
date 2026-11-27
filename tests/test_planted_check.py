"""Check 2 (docs/us92_no_participants.md): the recording sheet and the extraction of target and control measures, on synthetic responses."""
import pandas as pd

from src.serving import planted_check as PC


def test_sheet_is_balanced_deterministic_and_complete():
    s = PC.make_sheet()
    assert len(s) == 36 and list(s.read) == [f"r{i:02d}" for i in range(1, 37)]
    counts = s.groupby(["sub", "condition"]).size()
    assert (counts == 3).all() and len(counts) == 12
    assert PC.make_sheet().equals(s)                                           # same seed, same order
    assert not PC.make_sheet(seed=1).equals(s)
    assert set(s[s.condition == "normal"].heard_as) == {"as written"}


def _assessment(target_acc=9.0, flagged=False, control_flag=False):
    ph = lambda name, f=False, sc=1.9, p=0.05: {"phone": name, "start": 0, "end": 1, "score": sc, "mispronunciation_probability": p, "flagged": f}
    return {"sentence": {"accuracy": 8.0, "fluency": 8.0, "prosodic": 8.0, "total": 8.0}, "warnings": [],
            "words": [{"text": "She", "start": 0, "end": 1, "accuracy": 9.5, "phones": [ph("SH"), ph("IY0", control_flag)]},
                      {"text": "this", "start": 1, "end": 2, "accuracy": target_acc, "phones": [ph("DH", flagged, 0.4, 0.9 if flagged else 0.1), ph("IH0"), ph("S")]}]}


def test_extract_reads_target_and_controls():
    sub = PC.SUBS[0]
    r = PC.extract(_assessment(target_acc=4.0, flagged=True, control_flag=True), sub)
    assert r["target_word_accuracy"] == 4.0 and r["target_phone_flagged"] is True and r["target_phone_score"] == 0.4
    assert r["control_word_accuracy_mean"] == 9.5 and r["control_flags"] == 1
    assert PC.extract(_assessment(), sub)["control_flags"] == 0


def test_summary_keeps_every_read_and_counts_flags():
    rows = []
    for cond, accs, flags in (("normal", [9.0, 9.1, 8.9], [False] * 3), ("planted", [4.0, 5.0, 8.0], [True, True, False])):
        for a, f in zip(accs, flags):
            rows.append({"sub": "s1", "target_word": "this", "condition": cond, "heard_as": "dis (DH to D)" if cond == "planted" else "as written",
                         "target_word_accuracy": a, "target_phone_flagged": f, "control_flags": 0, "control_word_accuracy_mean": 9.0})
    s = PC.summarize(pd.DataFrame(rows)).set_index("sub")
    assert s.loc["s1", "planted_target_word_accuracy"] == "4.0 5.0 8.0" and s.loc["s1", "planted_target_phone_flagged"] == 2
    assert s.loc["all", "planted_target_phone_flagged"] == 2 and s.loc["all", "normal_target_phone_flagged"] == 0
