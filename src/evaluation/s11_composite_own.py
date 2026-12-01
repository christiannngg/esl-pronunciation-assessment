"""Sprint 11 / US 11.9: the composite's OWN 95% speaker-bootstrap intervals on the test predictions that US 11.5 already evaluated.

    python -m src.evaluation.s11_composite_own            # -> results/tables/s11/us119_composite_own.csv

This is NOT a new test look: it reads the same three-seed prediction bundles that `s11_ctx_test` read, applies the same validation-chosen decision rule,
and only adds an interval for the point value of each system (the US 11.5 table has paired differences, not intervals of the composite itself).
Needed so the external benchmark (T7/F8, T8) can say where the composite's word PCC stands against GOPT with the same kind of interval as every other
system: n_boot and seed are those of configs/baseline.yaml `bootstrap` (the interval of T7).
Rows: MT-GN15 (3-seed) and the composite (`ctxgop_wp`, 3-seed) for word_accuracy and phone_score (PCC) and phone_mispron_t1.0 (macro-F1).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.evaluation import report_frozen as RF
from src.evaluation import report_us43 as RU
from src.evaluation import report_us61 as R61
from src.models import frozen_heads as FH
from src.models import multitask as MT
from src.models.baselines import build_tasks, load_config as load_baseline_config

REPO = MT.REPO
OUT = REPO / "results" / "tables" / "s11"
REF_TAG = "mt63_gradnorm_a15"
HEADS = ["word_accuracy", "phone_score", "phone_mispron_t1.0"]
COLUMNS = ["system", "head", "metric", "value", "lo", "hi", "n_boot", "n_seeds"]


def interval_row(system: str, head: str, task, sys_: dict, n_boot: int, seed: int, n_seeds: int) -> dict:
    """Point value and percentile interval of the primary metric (PCC for regression heads, macro-F1 for the classification head)."""
    from src.evaluation import metrics as M
    y, p = RU._enc(task, sys_["y"]), RU._enc(task, sys_["pred"])
    fast = RF._fast(task)
    key = "pcc" if task.kind == "reg" else "macro_f1"
    ci = M.speaker_bootstrap(sys_["meta"]["speaker"].to_numpy(), y, p, fast, n_boot=n_boot, seed=seed)
    return {"system": system, "head": head, "metric": key, "value": float(fast(y, p)[key]), "lo": ci[key][0], "hi": ci[key][1], "n_boot": n_boot, "n_seeds": n_seeds}


def run(variant: str, out: Path, n_boot: int | None = None) -> pd.DataFrame:
    cfg, bcfg = MT.load_config(), load_baseline_config()
    n_boot = n_boot or int(bcfg["bootstrap"]["n_boot"])
    seed = int(bcfg["bootstrap"]["seed"])
    registry = build_tasks(bcfg)
    rows = []
    for h in HEADS:
        task = registry[h]
        srcs = {"MT-GN15 (3-seed)": [(cfg, REF_TAG)], f"composite ({variant})": [(cfg, f"s11_{variant}")]}
        seeds = R61.common_seeds([R61.available(s, task, [0, 1, 2]) for s in srcs.values()])
        if len(seeds) < 3:
            raise SystemExit(f"{h}: expected 3 common seeds, found {seeds}")
        y_all, meta = FH.load_labels(task)
        for name, src in srcs.items():
            b = R61.build_system(task, R61.load_sources(src, task, seeds), y_all, meta, 20, seed)
            rows.append(interval_row(name, h, task, b["sys"], n_boot, seed, len(seeds)))
    df = pd.DataFrame(rows, columns=COLUMNS)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "us119_composite_own.csv", index=False)
    return df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="ctxgop_wp")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--n-boot", type=int, default=None)
    a = ap.parse_args(argv)
    pd.set_option("display.width", 200)
    print(run(a.variant, Path(a.out), a.n_boot).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
