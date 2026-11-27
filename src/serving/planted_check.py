"""
US 9.2, Check 2 (see docs/us92_no_participants.md): planted pronunciation errors, read by the project author, scored by the live pipeline.

    python -m src.serving.planted_check sheet                       # writes the randomised recording sheet (36 reads); run once, before recording
    python -m src.serving.planted_check devices                     # lists the microphones ffmpeg can use (macOS)
    python -m src.serving.planted_check record --dir <recordings>   # records r01.wav ... in sheet order, one read at a time (resumes if stopped)
    python -m src.serving.planted_check run --dir <recordings>      # scores r01.*, r02.* ... (any format ffmpeg reads) through POST /assess

The six substitutions, the number of reads and the seed are fixed in the document before the first recording. The target word's accuracy, the
target phone's flag, and the *other* words in the sentence (controls, which should not move) are reported for every read, planted against normal.
This is one speaker imitating errors: it tests whether the feedback responds, not whether it is accurate on real learners.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.serving.settings import REPO_ROOT

OUT = REPO_ROOT / "results" / "tables" / "serving"
SEED = 0
READS = 3                                                 # normal reads and planted reads per substitution
# id, prompt in serving/prompts.json, target word, the canonical phone that is replaced, what the planted read sounds like
SUBS = [
    {"id": "s1", "prompt": "p01", "word": "this", "phone": "DH", "heard_as": "dis (DH to D)"},
    {"id": "s2", "prompt": "p02", "word": "very", "phone": "V", "heard_as": "wery (V to W)"},
    {"id": "s3", "prompt": "p13", "word": "think", "phone": "TH", "heard_as": "sink (TH to S)"},
    {"id": "s4", "prompt": "p16", "word": "three", "phone": "TH", "heard_as": "tree (TH to T)"},
    {"id": "s5", "prompt": "p03", "word": "little", "phone": "IH1", "heard_as": "leetle (IH to IY)"},
    {"id": "s6", "prompt": "p05", "word": "much", "phone": "CH", "heard_as": "mush (CH to SH)"},
]


def make_sheet(seed: int = SEED, reads: int = READS) -> pd.DataFrame:
    """Every substitution, `reads` normal and `reads` planted reads, in one fixed random order (r01, r02, ...)."""
    rows = [{"sub": s["id"], "prompt_id": s["prompt"], "target_word": s["word"], "condition": c} for s in SUBS for c in ("normal", "planted") for _ in range(reads)]
    order = np.random.default_rng(seed).permutation(len(rows))
    sheet = pd.DataFrame([rows[i] for i in order])
    sheet.insert(0, "read", [f"r{i:02d}" for i in range(1, len(sheet) + 1)])
    sheet["heard_as"] = [next(s["heard_as"] if c == "planted" else "as written" for s in SUBS if s["id"] == b) for b, c in zip(sheet["sub"], sheet.condition)]
    return sheet


def extract(assessment: dict, sub: dict) -> dict:
    """Target word, target phone and control words from one /assess response."""
    words = assessment["words"]
    ti = next((i for i, w in enumerate(words) if w["text"].lower() == sub["word"]), None)
    if ti is None:
        raise ValueError(f"target word '{sub['word']}' not in the response")
    target = words[ti]
    base = lambda label: label.rstrip("012")                                     # the response labels phones without the stress digit ("IH"), the bank with it ("IH1")
    phone = next((p for p in target["phones"] if base(p["phone"]) == base(sub["phone"])), None)
    controls = [w for i, w in enumerate(words) if i != ti]
    return {"target_word_accuracy": target["accuracy"],
            "target_phone_score": phone["score"] if phone else np.nan,
            "target_phone_probability": phone["mispronunciation_probability"] if phone else np.nan,
            "target_phone_flagged": bool(phone["flagged"]) if phone else np.nan,
            "control_word_accuracy_mean": float(np.mean([w["accuracy"] for w in controls])),
            "control_flags": int(sum(p["flagged"] for w in controls for p in w["phones"])),
            "sentence_accuracy": assessment["sentence"]["accuracy"], "sentence_total": assessment["sentence"]["total"],
            "warnings": ";".join(assessment["warnings"])}


def _count(flags: pd.Series) -> int:
    return int(sum(bool(v) for v in flags if pd.notna(v)))


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    """Per substitution, planted against normal, with every value kept (the three reads are listed, not averaged away)."""
    rows = []
    for sid, g in res.groupby("sub", sort=True):
        row = {"sub": sid, "target_word": g.target_word.iloc[0], "heard_as": g[g.condition == "planted"].heard_as.iloc[0]}
        for cond in ("normal", "planted"):
            c = g[g.condition == cond]
            row[f"{cond}_target_word_accuracy"] = " ".join(f"{v:.1f}" for v in c.target_word_accuracy)
            row[f"{cond}_target_phone_flagged"] = _count(c.target_phone_flagged)
            row[f"{cond}_control_flags"] = int(c.control_flags.sum())
            row[f"{cond}_control_word_accuracy_mean"] = round(float(c.control_word_accuracy_mean.mean()), 2)
        rows.append(row)
    total = pd.DataFrame([{"sub": "all", "planted_target_phone_flagged": _count(res[res.condition == "planted"].target_phone_flagged),
                           "planted_reads": int((res.condition == "planted").sum()),
                           "normal_target_phone_flagged": _count(res[res.condition == "normal"].target_phone_flagged),
                           "normal_reads": int((res.condition == "normal").sum())}])
    return pd.concat([pd.DataFrame(rows), total], ignore_index=True)


def devices() -> None:
    """Print the audio inputs ffmpeg sees on macOS (use the number with --device, e.g. ':0')."""
    import subprocess

    out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""], capture_output=True, text=True)
    print(out.stderr)


def record(directory: Path, device: str = ":0") -> None:
    """Record every read of the sheet, in order, to <read>.wav (16 kHz mono). Nothing is scored here, so no result can influence a recording.

    Enter starts and Enter stops. After each read you may redo it ONLY for a technical fault (silence, cough, clipped file); the redo and
    its reason are appended to planted_redo_log.txt, as the document requires. A file that already exists is skipped, so the session can be resumed.
    """
    import json
    import subprocess

    sheet = pd.read_csv(OUT / "planted_sheet.csv")
    texts = {p["id"]: p["text"] for p in json.loads((REPO_ROOT / "serving" / "prompts.json").read_text())}
    directory.mkdir(parents=True, exist_ok=True)
    for r in sheet.itertuples():
        target = directory / f"{r.read}.wav"
        if target.exists():
            continue
        while True:
            print(f"\n[{r.read}] ({r.Index + 1}/{len(sheet)})  {texts[r.prompt_id]}")
            print("   READ IT NORMALLY" if r.condition == "normal" else f"   PLANTED: say '{r.target_word}' as {r.heard_as}; rest of the sentence normal")
            input("   Enter to start recording... ")
            proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "avfoundation", "-i", device, "-ac", "1", "-ar", "16000", str(target)],
                                    stdin=subprocess.PIPE)
            input("   recording - Enter to stop... ")
            proc.stdin.write(b"q")
            proc.stdin.flush()
            proc.wait(timeout=15)
            fault = input("   technical fault (silence, cough, clipped)? type a reason to redo, or Enter to keep: ").strip()
            if not fault:
                break
            with open(OUT / "planted_redo_log.txt", "a") as log:
                log.write(f"{r.read}: redone, technical fault: {fault}\n")
            target.unlink(missing_ok=True)
    print(f"\nall {len(sheet)} reads recorded in {directory}")


def run(directory: Path) -> None:
    from fastapi.testclient import TestClient

    from src.serving.api import create_app
    from src.serving.bootstrap import build_service
    from src.serving.settings import Settings

    sheet = pd.read_csv(OUT / "planted_sheet.csv")
    files = {p.stem: p for p in directory.iterdir() if p.is_file() and not p.name.startswith(".")}
    missing = [r for r in sheet.read if r not in files]
    if missing:
        raise SystemExit(f"missing recordings for: {missing}")
    settings = Settings.from_env()
    subs = {s["id"]: s for s in SUBS}
    rows = []
    with TestClient(create_app(service=build_service(settings), settings=settings)) as client:
        for r in sheet.itertuples():
            path = files[r.read]
            resp = client.post("/assess", files={"audio": (path.name, path.read_bytes(), "application/octet-stream")}, data={"prompt_id": r.prompt_id})
            row = dict(r._asdict()) | {"file": path.name, "http_status": resp.status_code}
            if resp.status_code == 200:
                row |= extract(resp.json(), subs[r.sub])
            else:
                row |= {"error": resp.json().get("error"), "message": resp.json().get("message")}
            rows.append(row)
            print(r.read, r.sub, r.condition, resp.status_code, row.get("target_word_accuracy"), row.get("target_phone_flagged"))
    res = pd.DataFrame(rows).drop(columns=["Index"], errors="ignore")
    res.to_csv(OUT / "planted_results.csv", index=False)
    ok = res[res.http_status == 200]
    summarize(ok).to_csv(OUT / "planted_summary.csv", index=False)
    print(f"{len(ok)}/{len(res)} reads scored; wrote {OUT / 'planted_results.csv'} and planted_summary.csv")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["sheet", "devices", "record", "run"])
    ap.add_argument("--device", default=":0", help="avfoundation audio input for `record`, e.g. ':0'")
    ap.add_argument("--dir", type=Path)
    a = ap.parse_args(argv)
    if a.step == "sheet":
        OUT.mkdir(parents=True, exist_ok=True)
        sheet = make_sheet()
        sheet.to_csv(OUT / "planted_sheet.csv", index=False)
        print(sheet.to_string(index=False))
    elif a.step == "devices":
        devices()
    else:
        if a.dir is None:
            raise SystemExit("--dir <folder> is required")
        directory = a.dir.expanduser()
        if a.step == "record":
            record(directory, a.device)
        else:
            if not directory.is_dir():
                raise SystemExit(f"{directory} does not exist; record first (python -m src.serving.planted_check record --dir {a.dir})")
            run(directory)


if __name__ == "__main__":
    main()
