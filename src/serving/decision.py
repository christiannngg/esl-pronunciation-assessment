"""The decision rule behind the feedback the app shows: the phone "might need practice" threshold and the word-band cut-offs.

    v1   the Sprint 9 rule: flag a phone when P(mispronounced) > 0.5 (stats.json heads.phone_mispron_t1.0.decision); word bands at 5 and 8 (bands.ts)
    s11  the Sprint 11 / US 11.2 rule, selected on validation for the served seed-0 checkpoint (stats.json decision_s11; results/tables/s11/us112_decision.json)

Selected with Settings.decision or the ESL_DECISION environment variable, so the old behaviour stays reproducible.
    python -m src.serving.decision attach     # copy results/tables/s11/us112_decision.json into serving/stats.json under "decision_s11"
"""
from __future__ import annotations

import json
from pathlib import Path

from src.serving.schemas import Decision

REPO = Path(__file__).resolve().parents[2]
RULES = ("v1", "s11")
V1_BANDS = {"practice_below": 5.0, "clear_from": 8.0}


def load_decision(stats: dict, name: str = "s11") -> Decision:
    if name not in RULES:
        raise ValueError(f"unknown decision rule {name!r}; choose one of {RULES}")
    if name == "v1":
        thr = float(stats["heads"]["phone_mispron_t1.0"]["decision"]["positive_threshold"])
        return Decision(rule="v1", phone_threshold=thr, **V1_BANDS)
    if "decision_s11" not in stats:
        raise KeyError('stats.json has no "decision_s11"; run: python -m src.serving.decision attach (after python -m src.evaluation.s11_operating_points select)')
    d = stats["decision_s11"]
    return Decision(rule="s11", phone_threshold=float(d["phone_flag"]["threshold"]), practice_below=float(d["word_band"]["practice_below"]), clear_from=float(d["word_band"]["clear_from"]))


def phone_flag(probability: float, decision: Decision) -> bool:
    """The flag shown to the learner: strictly above the rule's threshold."""
    return bool(probability > decision.phone_threshold)


def attach(stats_path: Path, decision_path: Path) -> dict:
    stats = json.loads(Path(stats_path).read_text())
    d = json.loads(Path(decision_path).read_text())
    stats["decision_s11"] = {"phone_flag": d["phone_flag"], "word_band": d["word_band"], "primary": d["primary"], "rule": d["rule"],
                             "source": "results/tables/s11/us112_decision.json (US 11.2, selected on validation for the served seed-0 checkpoint)"}
    Path(stats_path).write_text(json.dumps(stats, indent=1))
    return stats["decision_s11"]


def main() -> None:
    import sys

    if sys.argv[1:] != ["attach"]:
        raise SystemExit(__doc__)
    print(json.dumps(attach(REPO / "serving" / "stats.json", REPO / "results" / "tables" / "s11" / "us112_decision.json"), indent=1))


if __name__ == "__main__":
    main()
