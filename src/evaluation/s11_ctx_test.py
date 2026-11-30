"""Sprint 11 / US 11.5: the ONE test evaluation of the selected context variant (composite: word / phone heads of `ctxgop_wp`, sentence heads of MT-GN15).

    python -m src.evaluation.s11_ctx_test --variant ctxgop_wp            # -> results/tables/s11/us115_test.csv, us115_test.json

Rules are in docs/sprint11_plan.md ("US 11.5 test rules"), written before the test predictions of the variant were read:
  * paired speaker bootstrap (2,000 resamples, project seed) of candidate minus MT-GN15 on identical test rows, seeds 0 to 2 averaged per row;
  * primary metric: PCC for the regression heads, macro-F1 for `phone_mispron_t1.0`; RMSE reported with its own interval; the four sentence heads are identical by construction;
  * family H7: Holm over the registered 7 tests per variant (untested heads count as p = 1);
  * the script refuses to run a second time unless --force (a second look is reported as such).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import metrics as M
from src.evaluation import report_frozen as RF
from src.evaluation import report_us43 as RU
from src.evaluation import report_us61 as R61
from src.evaluation.report_us81 import holm
from src.models import frozen_heads as FH
from src.models import multitask as MT
from src.models.baselines import build_tasks, load_config as load_baseline_config

REPO = MT.REPO
OUT = REPO / "results" / "tables" / "s11"
REF_TAG = "mt63_gradnorm_a15"
HEADS = ["word_accuracy", "phone_score", "phone_mispron_t1.0"]
SENT = ["sent_accuracy", "sent_fluency", "sent_prosodic", "sent_total"]
FAMILY = 7
N_BOOT = 2000


def adjust(p_raw: list[float], family: int = FAMILY) -> np.ndarray:
    """Holm over the registered family: the untested heads of the family count as p = 1."""
    p = np.concatenate([np.asarray(p_raw, float), np.ones(max(family - len(p_raw), 0))])
    return holm(p)[:len(p_raw)]


def reading(delta: float, lo: float, hi: float, p_holm: float) -> str:
    if not (lo > 0 or hi < 0) or not p_holm < 0.05:
        return "no significant change"
    return "better" if delta > 0 else "worse"


def pair_primary(task, ref: dict, cand: dict, n_boot: int, seed: int) -> dict:
    """Candidate minus reference on the primary metric (PCC for regression, macro-F1 for classification) plus RMSE for regression."""
    y = RU._enc(task, ref["y"])
    assert (y == RU._enc(task, cand["y"])).all() and (ref["meta"]["speaker"].to_numpy() == cand["meta"]["speaker"].to_numpy()).all()
    fast, spk = RF._fast(task), ref["meta"]["speaker"].to_numpy()
    pa, pb = RU._enc(task, ref["pred"]), RU._enc(task, cand["pred"])
    key = "pcc" if task.kind == "reg" else "macro_f1"
    t = M.paired_speaker_bootstrap(spk, y, pa, pb, fast, key, n_boot=n_boot, seed=seed)
    out = {"metric": key, "ref": fast(y, pa)[key], "cand": fast(y, pb)[key], **{k: t[k] for k in ("delta", "lo", "hi", "p")}}
    if task.kind == "reg":
        r = M.paired_speaker_bootstrap(spk, y, pa, pb, fast, "rmse", n_boot=n_boot, seed=seed)
        out.update({"rmse_ref": fast(y, pa)["rmse"], "rmse_cand": fast(y, pb)["rmse"], "rmse_delta": r["delta"], "rmse_lo": r["lo"], "rmse_hi": r["hi"], "rmse_p": r["p"]})
    return out


def run(variant: str, out: Path, n_boot: int = N_BOOT, force: bool = False) -> pd.DataFrame:
    dst = out / "us115_test.csv"
    if dst.exists() and not force:
        raise SystemExit(f"{dst} exists: the test split is evaluated once per system. Pass --force only for a deliberate (and reported) second look.")
    cfg = MT.load_config()
    bcfg = load_baseline_config()
    registry = build_tasks(bcfg)
    seed = int(bcfg["bootstrap"]["seed"])
    rows = []
    for h in HEADS:
        task = registry[h]
        src_ref, src_c = [(cfg, REF_TAG)], [(cfg, f"s11_{variant}")]
        seeds = R61.common_seeds([R61.available(src_ref, task, [0, 1, 2]), R61.available(src_c, task, [0, 1, 2])])
        if len(seeds) < 3:
            raise SystemExit(f"{h}: expected 3 common seeds, found {seeds}")
        y_all, meta = FH.load_labels(task)
        a = R61.build_system(task, R61.load_sources(src_ref, task, seeds), y_all, meta, 20, seed)                 # (its own interval is not used; the paired bootstrap below is)
        b = R61.build_system(task, R61.load_sources(src_c, task, seeds), y_all, meta, 20, seed)                 # (its own interval is not used; the paired bootstrap below is)
        rows.append({"head": h, "n_seeds": len(seeds), **pair_primary(task, a["sys"], b["sys"], n_boot, seed)})
    df = pd.DataFrame(rows)
    df["p_holm"] = adjust(df["p"].tolist())
    df["reading"] = [reading(r.delta, r.lo, r.hi, r.p_holm) for r in df.itertuples()]
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)
    (out / "us115_test.json").write_text(json.dumps({"variant": variant, "reference": REF_TAG, "n_boot": n_boot, "family": FAMILY, "sentence_heads": "identical to MT-GN15 by construction, not tested",
                                                    "heads": df.to_dict("records")}, indent=2, default=float))
    return df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="ctxgop_wp")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    df = run(a.variant, Path(a.out), a.n_boot, a.force)
    pd.set_option("display.width", 220)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
