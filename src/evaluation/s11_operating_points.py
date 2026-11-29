"""Sprint 11 / US 11.2: operating points of the feedback the app shows (phone "might need practice" flag, word bands), selected on validation by the rules
written in docs/sprint11_plan.md before any number was computed.

    python -m src.evaluation.s11_operating_points select    # validation only -> results/tables/s11/us112_selection.csv, us112_grid_*.csv, us112_decision.json
    python -m src.evaluation.s11_operating_points test      # test, ONCE      -> results/tables/s11/us112_operating_points.csv  (refuses to run a second time)
    python -m src.evaluation.s11_operating_points replay    # held-out replay + planted reads re-scored at the selected rule (descriptive)

Primary system: the served seed-0 checkpoint (results/analysis/s11/MT-GN15__<head>__{val,test}_seed0.npz). The 3-seed average is a sensitivity row only.
Phone flag: positive = expert phone score < 1; flag = P(mispronounced) > t, t in 0.005..0.5 step 0.005, maximum F2 (beta = 2), ties -> larger t. Current: 0.5.
Word band: low word = expert word accuracy < 7; "needs practice" = prediction < c1 (grid 0.05, 3..9.95, maximum F2, ties -> lower c1);
"clear" = prediction >= c2, the smallest grid value above which >= 95 % of the validation words have expert accuracy >= 8 (at least 100 words must remain
there; otherwise c2 stays 8; c2 > c1). Current: c1 = 5, c2 = 8 (app/web/src/scoring/bands.ts).
Family H4: paired 500-sample speaker bootstrap (seed 0) of F2(new) - F2(current) for the phone flag and for the word practice flag, Holm over the 2.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import metrics as M

REPO = Path(__file__).resolve().parents[2]
AN = REPO / "results" / "analysis" / "s11"
OUT = REPO / "results" / "tables" / "s11"
SERVING = REPO / "results" / "tables" / "serving"
PHONE_GRID = np.round(np.arange(0.005, 0.5 + 1e-9, 0.005), 3)
WORD_GRID = np.round(np.arange(3.0, 9.95 + 1e-9, 0.05), 2)
CURRENT = {"phone_threshold": 0.5, "practice_below": 5.0, "clear_from": 8.0}
LOW_WORD_BELOW, CLEAR_EXPERT_FROM, CLEAR_SHARE, CLEAR_MIN_N = 7.0, 8.0, 0.95, 100
BETA = 2.0
N_BOOT, SEED = 500, 0


# --------------------------------------------------------------------------- #
# pure helpers (numpy only, unit-tested)
# --------------------------------------------------------------------------- #
def counts(truth, flag) -> dict:
    t, f = np.asarray(truth, bool), np.asarray(flag, bool)
    return {"tp": int((t & f).sum()), "fp": int((~t & f).sum()), "fn": int((t & ~f).sum()), "n": int(len(t)), "pos": int(t.sum()), "flagged": int(f.sum())}


def prf(c: dict, beta: float = BETA) -> dict:
    tp, fp, fn, n = c["tp"], c["fp"], c["fn"], c["n"]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    f2 = (1 + beta ** 2) * p * r / (beta ** 2 * p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "f2": f2, "flagged_pct": 100.0 * c["flagged"] / n if n else float("nan"), "false_alarms_per_100": 100.0 * fp / n if n else float("nan")}


def f2_of(truth, flag) -> float:
    return prf(counts(truth, flag))["f2"]


def scan_phone(prob, y_pos, grid=PHONE_GRID) -> pd.DataFrame:
    prob, y_pos = np.asarray(prob, float), np.asarray(y_pos, bool)
    return pd.DataFrame([{"t": float(t), **counts(y_pos, prob > t), **prf(counts(y_pos, prob > t))} for t in grid])


def pick_max_f2(df: pd.DataFrame, col: str, larger_wins: bool) -> float:
    """Value of ``col`` with the maximum F2; ties go to the larger (phone threshold) or the lower (word cut-off) value."""
    best = df["f2"].max()
    cand = df.loc[np.isclose(df["f2"], best, atol=1e-12), col]
    return float(cand.max() if larger_wins else cand.min())


def scan_word(pred, expert, grid=WORD_GRID) -> pd.DataFrame:
    pred, low = np.asarray(pred, float), np.asarray(expert, float) < LOW_WORD_BELOW
    return pd.DataFrame([{"c1": float(c), **counts(low, pred < c), **prf(counts(low, pred < c))} for c in grid])


def pick_clear(pred, expert, c1: float, grid=WORD_GRID, share=CLEAR_SHARE, min_n=CLEAR_MIN_N, fallback=CURRENT["clear_from"]) -> float:
    """Smallest grid value c2 > c1 such that >= ``share`` of the words predicted >= c2 have expert accuracy >= 8, with at least ``min_n`` such words."""
    pred, expert = np.asarray(pred, float), np.asarray(expert, float)
    for c in grid:
        m = pred >= c
        if c > c1 and m.sum() >= min_n and (expert[m] >= CLEAR_EXPERT_FROM).mean() >= share:
            return float(c)
    return float(fallback)


def clear_stats(pred, expert, c2: float) -> dict:
    pred, expert = np.asarray(pred, float), np.asarray(expert, float)
    m = pred >= c2
    return {"clear_words": int(m.sum()), "clear_pct": 100.0 * m.mean(), "clear_expert_ge8_pct": float("nan") if not m.any() else 100.0 * (expert[m] >= CLEAR_EXPERT_FROM).mean()}


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj, run = np.empty(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #
def load(head: str, split: str, seed0: bool = True, d: Path = AN) -> dict:
    b = np.load(d / f"MT-GN15__{head}__{split}{'_seed0' if seed0 else ''}.npz", allow_pickle=False)
    return {k: b[k] for k in b.files}


def cmd_select(out: Path, an: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    res, rows = {}, []
    for label, seed0 in (("seed0", True), ("mean3", False)):
        v = load("phone_mispron_t1.0", "val", seed0, an)
        g = scan_phone(v["prob"], v["y"] == 1)
        t = pick_max_f2(g, "t", larger_wins=True)
        if seed0:
            g.to_csv(out / "us112_grid_phone_val.csv", index=False)
        cur = prf(counts(v["y"] == 1, v["prob"] > CURRENT["phone_threshold"]))
        new = g.loc[np.isclose(g["t"], t)].iloc[0]
        rows.append({"level": "phone_flag", "system": label, "param": "threshold", "current": CURRENT["phone_threshold"], "selected": t,
                     **{f"val_current_{k}": x for k, x in cur.items()}, **{f"val_new_{k}": float(new[k]) for k in cur}, "n_val": int(len(v["y"])), "n_val_pos": int((v["y"] == 1).sum())})
        w = load("word_accuracy", "val", seed0, an)
        gw = scan_word(w["pred"], w["y"])
        c1 = pick_max_f2(gw, "c1", larger_wins=False)
        c2 = pick_clear(w["pred"], w["y"], c1)
        if seed0:
            gw.to_csv(out / "us112_grid_word_val.csv", index=False)
        low = w["y"] < LOW_WORD_BELOW
        curw = prf(counts(low, w["pred"] < CURRENT["practice_below"]))
        neww = prf(counts(low, w["pred"] < c1))
        rows.append({"level": "word_practice", "system": label, "param": "practice_below", "current": CURRENT["practice_below"], "selected": c1,
                     **{f"val_current_{k}": x for k, x in curw.items()}, **{f"val_new_{k}": x for k, x in neww.items()}, "n_val": int(len(w["y"])), "n_val_pos": int(low.sum())})
        cs_cur, cs_new = clear_stats(w["pred"], w["y"], CURRENT["clear_from"]), clear_stats(w["pred"], w["y"], c2)
        rows.append({"level": "word_clear", "system": label, "param": "clear_from", "current": CURRENT["clear_from"], "selected": c2,
                     **{f"val_current_{k}": x for k, x in cs_cur.items()}, **{f"val_new_{k}": x for k, x in cs_new.items()}, "n_val": int(len(w["y"])), "n_val_pos": int((w["y"] >= CLEAR_EXPERT_FROM).sum())})
        if seed0:
            res = {"primary": "seed0 (served checkpoint)", "phone_flag": {"threshold": t, "current": CURRENT["phone_threshold"]},
                   "word_band": {"practice_below": c1, "clear_from": c2, "current_practice_below": CURRENT["practice_below"], "current_clear_from": CURRENT["clear_from"]},
                   "rule": {"beta": BETA, "phone_grid": [float(PHONE_GRID[0]), float(PHONE_GRID[-1]), 0.005], "word_grid": [float(WORD_GRID[0]), float(WORD_GRID[-1]), 0.05],
                            "low_word_below": LOW_WORD_BELOW, "clear_expert_from": CLEAR_EXPERT_FROM, "clear_share": CLEAR_SHARE, "clear_min_n": CLEAR_MIN_N}}
    pd.DataFrame(rows).to_csv(out / "us112_selection.csv", index=False)
    (out / "us112_decision.json").write_text(json.dumps(res, indent=1))
    return res


def _row(level, rule, params, truth, flag, ci) -> dict:
    c = counts(truth, flag)
    r = prf(c)
    row = {"level": level, "rule": rule, **params, **c, **r}
    for k, (lo, hi) in ci.items():
        row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
    return row


def _metric(truth_fn):
    """metric(y, p) for the bootstrap, where p is the 0/1 flag and ``truth_fn`` turns y into the positive-class boolean."""
    def f(y, p):
        c = counts(truth_fn(y), np.asarray(p) > 0)
        r = prf(c)
        return {"f2": r["f2"], "precision": r["precision"], "recall": r["recall"], "false_alarms_per_100": r["false_alarms_per_100"]}
    return f


def cmd_test(out: Path, an: Path, force: bool = False) -> pd.DataFrame:
    dst = out / "us112_operating_points.csv"
    if dst.exists() and not force:
        raise SystemExit(f"{dst} exists: the test set is evaluated once per system. Delete the file deliberately (or pass --force) to repeat.")
    dec = json.loads((out / "us112_decision.json").read_text())
    rows, pv, tests = [], [], []
    specs = [("phone_flag", "phone_mispron_t1.0", lambda y: np.asarray(y) == 1, "prob", [("current", {"threshold": CURRENT["phone_threshold"]}), ("new", {"threshold": dec["phone_flag"]["threshold"]})]),
             ("word_practice", "word_accuracy", lambda y: np.asarray(y, float) < LOW_WORD_BELOW, "pred",
              [("current", {"threshold": CURRENT["practice_below"]}), ("new", {"threshold": dec["word_band"]["practice_below"]})])]
    for level, head, truth_fn, col, rules in specs:
        t = load(head, "test", True, an)
        score, truth = t[col].astype(float), truth_fn(t["y"])
        flags = {}
        for name, p in rules:
            flags[name] = (score > p["threshold"]) if level == "phone_flag" else (score < p["threshold"])
        fn = _metric(truth_fn)
        for name, p in rules:
            ci = M.speaker_bootstrap(t["speaker"], t["y"], flags[name].astype(float), fn, N_BOOT, SEED)
            rows.append(_row(level, name, p, truth, flags[name], ci) | {"n_speakers": int(len(set(t["speaker"])))})
        d = M.paired_speaker_bootstrap(t["speaker"], t["y"], flags["current"].astype(float), flags["new"].astype(float), fn, "f2", n_boot=N_BOOT, seed=SEED)
        tests.append({"level": level, "f2_delta": d["delta"], "f2_delta_lo": d["lo"], "f2_delta_hi": d["hi"], "p_raw": d["p"]})
        pv.append(d["p"])
    adj = holm(pv)
    tdf = pd.DataFrame(tests).assign(p_holm=adj, holm_significant=adj < 0.05, family="H4")
    w = load("word_accuracy", "test", True, an)
    cl = []
    for name, c2 in (("current", CURRENT["clear_from"]), ("new", dec["word_band"]["clear_from"])):
        cl.append({"level": "word_clear", "rule": name, "threshold": c2, **clear_stats(w["pred"], w["y"], c2)})
    df = pd.concat([pd.DataFrame(rows), tdf, pd.DataFrame(cl)], ignore_index=True)
    df.to_csv(dst, index=False)
    return df


def cmd_replay(out: Path) -> pd.DataFrame:
    dec = json.loads((out / "us112_decision.json").read_text())
    t_new, c1_new, c2_new = dec["phone_flag"]["threshold"], dec["word_band"]["practice_below"], dec["word_band"]["clear_from"]
    d = pd.read_csv(SERVING / "heldout_replay_words.csv")
    bad = d["expert_phone_score"] < 1
    rows = []
    for name, t in (("current", CURRENT["phone_threshold"]), ("new", t_new)):
        c = counts(bad, d["mispron_probability"] > t)
        rows.append({"set": "heldout_replay_phones", "rule": name, "threshold": t, **c, **prf(c)})
    w = d.drop_duplicates(["utt_id", "word_idx"])
    low = w["expert_word_accuracy"] < LOW_WORD_BELOW
    for name, c1 in (("current", CURRENT["practice_below"]), ("new", c1_new)):
        c = counts(low, w["model_word_accuracy"] < c1)
        rows.append({"set": "heldout_replay_words", "rule": name, "threshold": c1, **c, **prf(c)})
    p = pd.read_csv(SERVING / "planted_results.csv")
    for cond in ("planted", "normal"):
        q = p[p["condition"] == cond]
        for name, t in (("current", CURRENT["phone_threshold"]), ("new", t_new)):
            rows.append({"set": f"planted_reads_{cond}", "rule": name, "threshold": t, "n": int(len(q)), "flagged": int((q["target_phone_probability"] > t).sum()),
                         "max_target_probability": float(q["target_phone_probability"].max())})
    df = pd.DataFrame(rows)
    df.to_csv(out / "us112_replay.csv", index=False)
    return df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=["select", "test", "replay"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--analysis", default=str(AN))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 240, "display.max_columns", 60)
    if a.cmd == "select":
        cmd_select(Path(a.out), Path(a.analysis))
        print(pd.read_csv(Path(a.out) / "us112_selection.csv").T.to_string())
    elif a.cmd == "test":
        print(cmd_test(Path(a.out), Path(a.analysis), a.force).T.to_string())
    else:
        print(cmd_replay(Path(a.out)).to_string(index=False))


if __name__ == "__main__":
    main()
