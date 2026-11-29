"""The independent audit must stay green: registry values re-read from source, Holm/improvement recomputed,
Check 1 and Check 2 statistics recomputed from raw rows."""
import pytest

from src.evaluation import audit_numbers as A


def test_audit_has_no_failures(monkeypatch):
    monkeypatch.setattr(A, "FAILS", [])
    monkeypatch.setattr(A, "NOTES", [])
    monkeypatch.setattr(A, "COUNTS", {})
    n = A.audit_registry()
    A.audit_consistency()
    A.audit_heldout()
    A.audit_planted()
    A.audit_external()
    assert n > 600
    assert A.FAILS == []
    assert sum(A.COUNTS.values()) > 1000


def test_audit_detects_a_wrong_registry_value(monkeypatch, tmp_path):
    import json
    reg = json.load(open(A.REPO / "results/final/numbers.json"))
    reg["numbers"][0]["value"] += 1.0
    bad = tmp_path / "numbers.json"
    bad.write_text(json.dumps(reg))
    real_open = open

    def fake_open(path, *a, **k):
        return real_open(bad if str(path).endswith("results/final/numbers.json") else path, *a, **k)

    monkeypatch.setattr("builtins.open", fake_open)
    monkeypatch.setattr(A, "FAILS", [])
    monkeypatch.setattr(A, "COUNTS", {})
    A.audit_registry()
    assert any("value_matches_source" in f for f in A.FAILS)
