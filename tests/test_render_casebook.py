"""US 10.1b: the casebook can only contain numbers that come from the registry."""
import pytest

from src.evaluation import render_casebook as RC


def test_template_has_no_hand_typed_decimals():
    assert RC.lint(RC.TMPL.read_text()) == []


def test_lint_catches_a_typed_number():
    assert RC.lint("the gap is 0.125 and US 8.3 and {{x}}") == ["0.125"]
    assert RC.lint("US 4.2, 4.3 and p < 0.001 and alpha 1.5") == []


def test_every_placeholder_resolves():
    RC.render(RC.TMPL.read_text(), RC.load_registry())


def test_missing_key_raises():
    with pytest.raises(KeyError):
        RC.render("{{no.such.key}}", RC.load_registry())


def test_formats():
    e = {"value": 0.0296, "precision": 3}
    assert RC.fmt(e, None) == "0.030" and RC.fmt(e, "+") == "+0.030" and RC.fmt({"value": 0.0, "precision": 3}, "p") == "< 0.002"
    assert RC.fmt({"value": 0.256, "precision": 3}, "p") == "= 0.256" and RC.fmt({"value": 30.0, "precision": 3}, "int") == "30"


def test_rendered_casebook_is_current():
    assert RC.OUT.read_text() == RC.render(RC.TMPL.read_text(), RC.load_registry())


def test_spot_numbers_match_the_sprint_tables():
    reg = RC.load_registry()
    text = RC.OUT.read_text()
    for key in ("us83.phone_mispron_t1.0.gap_fix", "transfer.phone_mispron_t1.0.delta", "us53.sent_accuracy.test_after"):
        assert RC.fmt(reg[key], None) in text or RC.fmt(reg[key], "+") in text
