"""Sprint 11 / US 11.2-11.3: validation predictions of the served system (MT-GN15, seed-averaged) from the jobs that are already on disk.

    python -m src.evaluation.s11_val_predictions            # -> results/analysis/s11/MT-GN15__<task>__val.npz   (and checks the test rows)

No inference is needed: every Sprint 6.3 job stored its validation and test predictions (`val_pred`, `test_pred`, `*_rows`) next to the test ones,
and `report_us51.pooled_ft` averages the three seeds with the same rule that produced the US 7.1 bundles. The script therefore also rebuilds the TEST
side and asserts that it equals the existing `results/analysis/us71/MT-GN15__<task>.npz` bundle (y, pred, speaker), so the validation arrays come from the
same predictions that the headline numbers used.

Seed 0 alone (the checkpoint that is actually served) is written as MT-GN15__<task>__{val,test}_seed0.npz; the test file is only read by the one test evaluation of each story.
Keys of each npz: y, pred, speaker (as the us71 bundles) and, for the mispronunciation head, prob (seed-averaged positive-class probability).
Only the validation speakers are written here; the test side is never used for a selection in Sprint 11.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.evaluation import report_frozen as RF
from src.evaluation import report_us51 as R51
from src.evaluation import report_us61 as R61
from src.evaluation import report_us63 as R63
from src.evaluation import report_us71 as R71
from src.evaluation import report_us71_pairs as P71
from src.models import frozen_heads as FH
from src.models import multitask as MT

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "analysis" / "s11"
SYSTEM = "MT-GN15"


def val_path(task: str, out: Path = OUT) -> Path:
    return out / f"{SYSTEM}__{task}__val.npz"


def build(task_name: str, registry: dict, srcs: dict, seeds: list[int]) -> dict:
    task, source = registry[task_name], [srcs[task_name]]
    seeds = R61.common_seeds([R61.available(source, task, seeds)])
    assert seeds, f"{task_name}: no finished jobs for {srcs[task_name]}"
    jobs = R61.load_sources(source, task, seeds)
    y_all, meta = FH.load_labels(task)
    d = R51.pooled_ft(task, jobs, y_all, meta)
    return {"task": task, "seeds": list(seeds), "val": d["val"], "test": d["test"]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = MT.load_config()
    c63 = cfg["compare63"]
    srcs = R63.part_sources(c63, c63["candidates"]["gradnorm_a15"])
    seeds = sorted(set(MT.load_config(c63["reference"]["variant"])["seeds"]))
    from src.models.baselines import build_tasks, load_config
    registry = build_tasks(load_config())
    for name in R71.SO762:
        r = build(name, registry, srcs, seeds)
        task = r["task"]
        # the test side must reproduce the published bundle exactly
        bt = P71.load_bundle(SYSTEM, name)
        assert bt is not None, f"missing us71 bundle for {name}"
        ty, tp = RF._enc(task, r["test"]["y"]), RF._enc(task, r["test"]["pred"])
        assert np.array_equal(np.asarray(bt["y"]), np.asarray(ty)), f"{name}: test y differs from the us71 bundle"
        assert np.allclose(np.asarray(bt["pred"], float), np.asarray(tp, float), atol=1e-5), f"{name}: test pred differs from the us71 bundle"
        v = r["val"]
        extra = {}
        if "proba" in v:
            extra["prob"] = np.asarray(v["proba"])[:, 1].astype(np.float32)
        np.savez_compressed(val_path(name, out), y=np.asarray(RF._enc(task, v["y"])), pred=np.asarray(RF._enc(task, v["pred"])),
                            speaker=v["meta"]["speaker"].to_numpy().astype(str), rows=np.asarray(v["rows"]), seeds=np.asarray(r["seeds"]), **extra)
        # the SERVED model is the seed-0 checkpoint (serving/stats.json), so thresholds are tied to its own outputs: keep seed 0 apart, validation AND test
        r0 = build(name, registry, srcs, [0])
        assert r0["seeds"] == [0] and np.array_equal(r0["val"]["rows"], v["rows"]) and np.array_equal(r0["test"]["rows"], r["test"]["rows"]), f"{name}: seed-0 rows differ"
        for split in ("val", "test"):
            d0 = r0[split]
            ex0 = {"prob": np.asarray(d0["proba"])[:, 1].astype(np.float32)} if "proba" in d0 else {}
            np.savez_compressed(out / f"{SYSTEM}__{name}__{split}_seed0.npz", y=np.asarray(RF._enc(task, d0["y"])), pred=np.asarray(RF._enc(task, d0["pred"])),
                                speaker=d0["meta"]["speaker"].to_numpy().astype(str), rows=np.asarray(d0["rows"]), **ex0)
        print(f"[s11-val] {name}: {len(v['y'])} validation rows, {len(set(v['meta']['speaker']))} speakers, seeds {r['seeds']}; test rows match the us71 bundle")


if __name__ == "__main__":
    main()
