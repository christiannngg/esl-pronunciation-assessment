"""
Sprint 10: can the alignment itself tell that the wrong sentence was read? (guard calibration, see src/serving/guard.py)

    python -m src.serving.mismatch_check select [--set validate]    # 52 held-out test recordings by a fixed rule + their prompt bank (pandas only)
    python -m src.serving.mismatch_check run [--set validate]       # aligns every clip to its OWN sentence and to three OTHER sentences; needs MFA (about 15 minutes)
    python -m src.serving.mismatch_check analyze [--set validate]   # calibrate: per-feature separation and thresholds (mismatch_summary.csv);
                                                                    # validate: the frozen rules in guard.DEFAULT_RULES on 52 other clips (mismatch_validate_summary.csv)

The validation set is every second position of a 104-point grid over the same sorted eligible list, minus the calibration clips, so no clip is in both.

Matched = a clip aligned to the sentence its speaker read (real learner speech, 52 clips). Mismatched = the same clip aligned to a different test
sentence (i + 7, i + 19, i + 31 positions along, skipping pairs whose text is identical). These mismatches are synthetic: a clip scored against
someone else's sentence, not a learner who misread a line. A clip the aligner rejects outright is counted as already caught by the existing check.
The 52 clips are chosen without looking at any feature; thresholds are set on the matched clips (their 95th percentile) and then reported on the
mismatched ones, so the false-alarm rate on matched clips is fixed in advance at about 5 %.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd

from src.serving import heldout_replay as H
from src.serving.guard import FEATURES, alignment_features
from src.serving.settings import SERVING_DIR, Settings

N_CLIPS = 52
SHIFTS = (7, 19, 31)
FP_RATE = 0.05
OUT = H.OUT


def paths(which: str) -> dict:
    """File locations for the 'calibrate' (original names) or 'validate' set."""
    tag = "" if which == "calibrate" else "_validate"
    work = SERVING_DIR / f"work_mismatch{tag}"
    return {"work": work, "prompts": work / "prompts.json", "selection": OUT / f"mismatch{tag}_selection.csv",
            "features": OUT / f"mismatch{tag}_features.csv", "summary": OUT / f"mismatch{tag}_summary.csv"}


def select(t: dict, which: str = "calibrate") -> pd.DataFrame:
    elig = H.eligible(t)
    chosen = H.select(elig, N_CLIPS)
    if which == "validate":
        pos = np.linspace(0, len(elig) - 1, 2 * N_CLIPS).astype(int)[1::2]
        chosen = elig.iloc[pos]
        chosen = chosen[~chosen.utt_id.isin(H.select(elig, N_CLIPS).utt_id)].reset_index(drop=True)
        assert len(chosen) >= 40, "validation set too small after removing calibration clips"
    chosen["prompt_id"] = [f"m{i:02d}" for i in range(1, len(chosen) + 1)]
    P = paths(which)
    P["work"].mkdir(parents=True, exist_ok=True)
    P["prompts"].write_text(json.dumps(H.build_prompts(chosen.utt_id.tolist(), t, id_prefix="m"), indent=1))
    chosen[["prompt_id", "utt_id", "speaker", "age_group", "duration_s"]].to_csv(P["selection"], index=False)
    return chosen


def pairs(sel: pd.DataFrame, texts: dict[str, str]) -> list[tuple[str, str, str, int]]:
    """(utt_id, prompt_id, kind, shift) for every matched and mismatched alignment, in a fixed order."""
    n = len(sel)
    out = []
    for i, row in enumerate(sel.itertuples()):
        out.append((row.utt_id, row.prompt_id, "matched", 0))
        for k in SHIFTS:
            other = sel.iloc[(i + k) % n].prompt_id
            if texts[other] != texts[row.prompt_id]:
                out.append((row.utt_id, other, "mismatched", k))
    return out


def run(which: str = "calibrate") -> None:
    import soundfile  # noqa: F401  (fail early if the audio stack is missing)

    from src.serving.audio import AudioPreparer
    from src.serving.errors import AssessmentError
    from src.serving.prompts import PromptBank

    t = H.load_tables()
    P = paths(which)
    sel = pd.read_csv(P["selection"], dtype={"utt_id": str})
    settings = replace(Settings.from_env(), prompts=P["prompts"], work_dir=P["work"] / "mfa")
    bank = PromptBank.from_file(P["prompts"])
    texts = {p.id: p.text for p in bank}
    aligner, audio = H.replay_aligner(bank, settings), AudioPreparer(settings)
    rows = []
    todo = pairs(sel, texts)
    for n, (utt, pid, kind, shift) in enumerate(todo, 1):
        prepared = audio.prepare((t["audio_dir"] / f"{utt}.wav").read_bytes())
        row = {"utt_id": utt, "prompt_id": pid, "kind": kind, "shift": shift, "duration_s": prepared.duration_s}
        try:
            row.update(status="aligned", **alignment_features(aligner.align(prepared.samples, bank.get(pid)), prepared.duration_s))
        except AssessmentError as error:
            row.update(status="rejected", reason=error.message)
        rows.append(row)
        print(f"{n}/{len(todo)} {utt} -> {pid} ({kind}): {row['status']}", flush=True)
    pd.DataFrame(rows).to_csv(P["features"], index=False)
    print(f"wrote {P['features']}")


def auc(matched: np.ndarray, mismatched: np.ndarray) -> float:
    """P(a mismatched value > a matched value), ties counted half."""
    greater = (mismatched[:, None] > matched[None, :]).mean()
    ties = (mismatched[:, None] == matched[None, :]).mean()
    return float(greater + 0.5 * ties)


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    matched = df[(df.kind == "matched") & (df.status == "aligned")]
    mism = df[df.kind == "mismatched"]
    rejected = mism[mism.status == "rejected"]
    mism = mism[mism.status == "aligned"]
    rows = [{"feature": "(counts)", "matched_aligned": len(matched), "matched_rejected": int(((df.kind == "matched") & (df.status == "rejected")).sum()),
             "mismatched_aligned": len(mism), "mismatched_rejected": len(rejected)}]
    for f in FEATURES:
        a = auc(matched[f].to_numpy(float), mism[f].to_numpy(float))
        direction = "high" if a >= 0.5 else "low"
        q = 1 - FP_RATE if direction == "high" else FP_RATE
        threshold = float(np.quantile(matched[f], q))
        fires = (lambda s: s >= threshold) if direction == "high" else (lambda s: s <= threshold)
        rows.append({"feature": f, "auc": max(a, 1 - a), "direction": direction, "threshold": threshold,
                     "matched_flagged": float(fires(matched[f]).mean()), "mismatched_flagged": float(fires(mism[f]).mean())})
    return pd.DataFrame(rows)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the frozen rules in guard.DEFAULT_RULES (nothing is re-fitted) and count what fires."""
    from src.serving.guard import DEFAULT_RULES

    assert DEFAULT_RULES, "freeze the rule in guard.DEFAULT_RULES before validating"
    fires = lambda row: any(rule.fires(row) for rule in DEFAULT_RULES)
    rows = []
    for kind in ("matched", "mismatched"):
        sub = df[df.kind == kind]
        rejected = int((sub.status == "rejected").sum())
        aligned = sub[sub.status == "aligned"]
        flagged = int(aligned.apply(fires, axis=1).sum())
        rows.append({"kind": kind, "alignments": len(sub), "rejected_by_aligner": rejected, "aligned": len(aligned), "flagged_by_guard": flagged,
                     "flagged_rate": flagged / max(len(aligned), 1)})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["select", "run", "analyze"])
    ap.add_argument("--set", dest="which", choices=["calibrate", "validate"], default="calibrate")
    a = ap.parse_args(argv)
    if a.step == "select":
        print(select(H.load_tables(), a.which).to_string(index=False))
    elif a.step == "run":
        run(a.which)
    else:
        P = paths(a.which)
        df = pd.read_csv(P["features"], dtype={"utt_id": str})
        summary = analyze(df) if a.which == "calibrate" else validate(df)
        summary.to_csv(P["summary"], index=False)
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
