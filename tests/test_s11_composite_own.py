import numpy as np
import pandas as pd

from src.evaluation import s11_composite_own as C
from src.models.baselines import build_tasks, load_config


def test_interval_row_brackets_the_point_value_and_uses_pcc_for_regression():
    rng = np.random.default_rng(0)
    n, spk = 600, np.repeat(np.arange(30), 20)
    y = rng.uniform(0, 10, n)
    sys_ = {"y": y, "pred": y + rng.normal(0, 2, n), "meta": pd.DataFrame({"speaker": spk})}
    task = build_tasks(load_config())["word_accuracy"]
    r = C.interval_row("composite", "word_accuracy", task, sys_, n_boot=100, seed=0, n_seeds=3)
    assert r["metric"] == "pcc" and r["lo"] < r["value"] < r["hi"] and r["n_seeds"] == 3
    assert list(r) == C.COLUMNS
