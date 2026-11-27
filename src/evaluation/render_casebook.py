"""
US 10.1b: render docs/weakness_fix_casebook.md from docs/weakness_fix_casebook.tmpl.md.

The template has no numbers of its own. Every decimal is a placeholder `{{key}}`, `{{key|+}}` (signed) or `{{key|int}}` or `{{key|p}}` (a bootstrap p-value), resolved from
results/final/numbers.json (which report_final re-checks against the sprint tables). `render` raises if a key is missing, and `lint` lists any
decimal number left in the template outside a placeholder, so a number typed by hand cannot get into the casebook.

    python -m src.evaluation.render_casebook
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TMPL = REPO / "docs" / "weakness_fix_casebook.tmpl.md"
OUT = REPO / "docs" / "weakness_fix_casebook.md"
REGISTRY = REPO / "results" / "final" / "numbers.json"

_PLACEHOLDER = re.compile(r"\{\{\s*([^|}]+?)\s*(?:\|\s*(\w+|\+))?\s*\}\}")
# labels that look like decimals but are names, not results
_ALLOWED = [r"US \d+\.\d+[a-z]?(?:(?:,| to| and) \d+\.\d+[a-z]?)*", r"wav2vec 2\.0", r"Sprint \d+", r"alpha 1\.5", r"phone_mispron_t1\.0", r"p < 0\.001", r"p < 0\.05", r"p < 0\.002", r"\bv\d+\.\d+\b"]


def load_registry(path: Path = REGISTRY) -> dict[str, dict]:
    return {e["key"]: e for e in json.loads(path.read_text())["numbers"]}


def fmt(entry: dict, flt: str | None) -> str:
    v = float(entry["value"])
    if flt == "int":
        return str(int(round(v)))
    p = int(entry.get("precision", 3))
    if flt == "p":                                                # bootstrap p has resolution 1/500, so 0 is reported as below that
        return "< 0.002" if v < 0.002 else f"= {v:.{p}f}"
    return f"{v:+.{p}f}" if flt == "+" else f"{v:.{p}f}"


def render(text: str, reg: dict[str, dict]) -> str:
    missing = sorted({m.group(1) for m in _PLACEHOLDER.finditer(text) if m.group(1) not in reg})
    if missing:
        raise KeyError(f"keys not in numbers.json: {missing}")
    return _PLACEHOLDER.sub(lambda m: fmt(reg[m.group(1)], m.group(2)), text)


def lint(text: str) -> list[str]:
    """Decimal numbers in the template that are not placeholders (and not an allowed label)."""
    bare = _PLACEHOLDER.sub("", text)
    for pat in _ALLOWED:
        bare = re.sub(pat, "", bare)
    return sorted(set(re.findall(r"(?<![\w.])\d+\.\d+(?![\w.])", bare)))


def main() -> None:
    text = TMPL.read_text()
    bad = lint(text)
    if bad:
        raise SystemExit(f"hand-typed decimals in the template: {bad}")
    out = render(text, load_registry())
    OUT.write_text(out)
    print(f"[render_casebook] {len(_PLACEHOLDER.findall(text))} numbers resolved -> {OUT}")


if __name__ == "__main__":
    main()
