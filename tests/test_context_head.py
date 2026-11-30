"""US 11.5 tests: the context head over phone tokens (src/models/context_head.py) and its wiring into src/models/multitask.py.

Numpy tests run anywhere; torch tests use the tiny random WavLM of test_finetune.py (CPU, seconds). The synthetic world of test_finetune.py has no word table,
so ``world_w`` adds one (2 words of 2 phones per utterance, the same shape as SpeechOcean762).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models import context_head as CH
from src.models import finetune as ft
from src.models import multitask as mt

from test_finetune import SR, _task, _tiny_encoder, world  # noqa: F401


# ---- numpy helpers ----------------------------------------------------------- #
def test_batch_context_offsets_words_per_utterance():
    # utterance 0: phones of words 0,0,1 ; utterance 1: phones of words 0,1,1,2 ; word counts 2 and 3
    wop, n = CH.batch_context(np.array([0, 0, 1, 0, 1, 1, 2]), [3, 4], [2, 3])
    np.testing.assert_array_equal(wop, [0, 0, 1, 2, 3, 3, 4])
    assert n == 5
    wop, n = CH.batch_context(np.array([0, 0]), [2], [1])                          # a one-word utterance
    np.testing.assert_array_equal(wop, [0, 0]) and n == 1


def test_batch_context_refuses_inconsistent_inputs():
    with pytest.raises(ValueError, match="cover"):
        CH.batch_context(np.array([0, 0, 1]), [2], [2])
    with pytest.raises(ValueError, match="points to word"):
        CH.batch_context(np.array([0, 2]), [2], [2])


def test_ctx_settings_defaults_and_validation():
    assert CH.ctx_settings({}) is None and CH.ctx_settings({"ctx": None}) is None
    c = CH.ctx_settings({"ctx": {"gop": True}})
    assert c["d"] == 256 and c["layers"] == 2 and c["heads"] == 4 and c["dropout"] == 0.1 and c["gop"] is True
    with pytest.raises(ValueError, match="divisible"):
        CH.ctx_settings({"ctx": {"d": 100, "heads": 8}})


def test_gop_extras_align_by_key_fill_and_refuse_foreign_files():
    meta = pd.DataFrame({"utt_id": ["00010", "00010", "00020", "00020"], "word_idx": [0, 0, 0, 1], "phone_idx": [0, 1, 0, 0]})
    t1 = pd.DataFrame({"utt_id": ["10", "10"], "word_idx": [0, 0], "phone_idx": [1, 0], "outcome": ["substitution", "match"], "gop_mean": [-2.0, -0.5]})
    t2 = pd.DataFrame({"utt_id": ["20", "20"], "word_idx": [0, 1], "phone_idx": [0, 0], "outcome": ["deletion", "match"], "gop_mean": [np.nan, -1.0]})
    ex = CH.gop_extras(meta, [t1, t2], max_missing=0.5)
    assert ex.shape == (4, 2) and ex.dtype == np.float32
    np.testing.assert_allclose(ex[:2], [[-0.5, 0.0], [-2.0, 1.0]])                  # matched by (utt, word, phone), not by order
    assert ex[3, 0] == -1.0 and ex[3, 1] == 0.0
    assert np.isfinite(ex).all() and ex[2, 1] == 1.0 and ex[2, 0] == pytest.approx(np.median([-0.5, -2.0, -1.0]))     # a non-finite GOP -> median; its known mismatch is kept
    with pytest.raises(ValueError, match="do not match"):
        CH.gop_extras(meta, [t1, t2])                                                   # 1 of 4 rows uncovered is far above the 1 % default
    with pytest.raises(ValueError, match="do not match"):
        CH.gop_extras(meta.assign(utt_id=["90", "90", "91", "91"]), [t1, t2])


# ---- the transformer block ---------------------------------------------------- #
def _block(d_in=6, d=16, **kw):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    return CH.build_context_class()(d_in, d, 2, 4, 0.0, 32).eval()


def test_block_shapes_one_word_and_many_words():
    torch = pytest.importorskip("torch")
    b = _block()
    pc, wc = b(torch.randn(3, 6), [3], torch.zeros(3, dtype=torch.long), 1)            # one utterance, one word
    assert pc.shape == (3, 16) and wc.shape == (1, 16)
    pc, wc = b(torch.randn(7, 6), [3, 4], torch.tensor([0, 0, 1, 2, 3, 3, 4]), 5)       # two utterances, five words
    assert pc.shape == (7, 16) and wc.shape == (5, 16)
    pc, wc = b(torch.randn(1, 6), [1], torch.zeros(1, dtype=torch.long), 1)             # a single phone
    assert pc.shape == (1, 16) and torch.isfinite(pc).all()


def test_word_context_is_the_mean_of_its_phone_contexts():
    torch = pytest.importorskip("torch")
    b = _block()
    pc, wc = b(torch.randn(5, 6), [5], torch.tensor([0, 0, 1, 1, 1]), 2)
    torch.testing.assert_close(wc[0], pc[:2].mean(0))
    torch.testing.assert_close(wc[1], pc[2:].mean(0))


def test_padding_and_batch_neighbours_do_not_change_an_utterance_but_its_own_neighbours_do():
    torch = pytest.importorskip("torch")
    b = _block()
    a, c = torch.randn(3, 6), torch.randn(6, 6)
    alone, _ = b(a, [3], torch.zeros(3, dtype=torch.long), 1)
    batched, _ = b(torch.cat([a, c]), [3, 6], torch.tensor([0, 0, 0, 1, 1, 1, 1, 1, 1]), 2)
    torch.testing.assert_close(alone, batched[:3], rtol=1e-5, atol=1e-6)               # padding (utterance 0 is padded to 6) is masked
    a2 = a.clone()
    a2[2] += 1.0
    moved, _ = b(a2, [3], torch.zeros(3, dtype=torch.long), 1)
    assert not torch.allclose(alone[0], moved[0], atol=1e-5)                          # phone 0 sees phone 2


def test_position_embedding_is_clamped_for_long_utterances():
    torch = pytest.importorskip("torch")
    b = _block()
    pc, _ = b(torch.randn(40, 6), [40], torch.zeros(40, dtype=torch.long), 1)        # max_len is 32
    assert pc.shape == (40, 16) and torch.isfinite(pc).all()


# ---- wiring into the multi-task model ----------------------------------------- #
@pytest.fixture()
def world_w(world):
    """The synthetic world plus a word table (2 words x 2 phones per utterance) and its alignments / side features."""
    rng = np.random.default_rng(1)
    root = world / "data" / "processed"
    tab, ali = root / "features" / "tables", root / "alignments"
    ph = pd.read_csv(tab / "so762_phone_meta.csv.gz", dtype={"utt_id": str, "speaker": str})
    ph_ali = pd.read_csv(ali / "so762_phones.csv.gz", dtype={"utt_id": str})
    w = ph.groupby(["utt_id", "word_idx"], sort=False).agg(speaker=("speaker", "first"), split=("split", "first"), gender=("gender", "first"),
                                                          age_group=("age_group", "first")).reset_index()
    w["word"] = "AH"
    w["y_word_accuracy"] = rng.integers(0, 11, len(w)).astype(float)
    w = w[["utt_id", "word_idx", "word", "y_word_accuracy", "speaker", "split", "gender", "age_group"]]
    w.to_csv(tab / "so762_word_meta.csv.gz", index=False)
    wa = ph_ali.groupby(["utt_id", "word_idx"], sort=False).agg(start=("start", "min"), end=("end", "max")).reset_index()
    wa.to_csv(ali / "so762_words.csv.gz", index=False)
    np.save(tab / "so762_word_side_X.npy", rng.standard_normal((len(w), 4)).astype(np.float32))
    return world


NAMES = ("sent_accuracy", "word_accuracy", "phone_score", "phone_mispron_t1.0")


def _md(world):
    return mt.MTData([_task(n) for n in NAMES], False, split_csv=world / "speakers.csv")


def _specs(md):
    return [{"name": n, "table": md.tasks[n].table, "pool_kind": md.td[n].pool_kind, "d_side": md.td[n].side.shape[1],
             "d_out": 1 if md.tasks[n].kind == "reg" else len(md.tasks[n].labels)} for n in md.names]


def _ctx(md, d_extra=0, extra_t=None):
    pt, wt = md.tasks["phone_score"].table, md.tasks["word_accuracy"].table
    cm = {**CH.DEFAULT, "d": 16, "heads": 4, "dropout": 0.0, "max_len": 32, "phone_table": pt, "word_table": wt, "d_extra": d_extra}
    cd = {"phone_table": pt, "word_table": wt, "word_idx": md.td["phone_score"].meta["word_idx"].to_numpy(np.int64), "extra_t": extra_t}
    return cm, cd


def _batch(md, ctx_data, n=3, split="train"):
    torch = pytest.importorskip("torch")
    utts = md.utt_split(0)[split][:n]
    side_t = {k: torch.as_tensor(md.td[k].side) for k in md.names}
    return mt.collate_mt(md, utts, "cpu", side_t, None, ctx=ctx_data)


def test_collate_adds_phone_to_word_index_and_extras(world_w):
    torch = pytest.importorskip("torch")
    md = _md(world_w)
    extra = torch.arange(len(md.td["phone_score"].meta) * 2, dtype=torch.float32).reshape(-1, 2)
    cm, cd = _ctx(md, 2, extra)
    x, lens, spans, rows, side, _ = _batch(md, cd)
    c = spans["_ctx"]
    assert c["counts"] == [4, 4, 4] and c["n_words"] == 6
    np.testing.assert_array_equal(c["word_of_phone"].numpy(), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    np.testing.assert_array_equal(side["_ctx_extra"].numpy(), extra.numpy()[rows["phone_score"]])
    assert len(rows["word_accuracy"]) == 6


def test_model_with_context_has_the_right_shapes_and_unchanged_sentence_head(world_w):
    torch = pytest.importorskip("torch")
    md = _md(world_w)
    cm, cd = _ctx(md)
    enc = _tiny_encoder()
    MT = mt.build_mt_model_class()
    torch.manual_seed(0)
    base = MT(enc, [0, 1, 2, 3], _specs(md), "mlp", 8, 0.0).eval()
    torch.manual_seed(0)
    ctxm = MT(enc, [0, 1, 2, 3], _specs(md), "mlp", 8, 0.0, "per_head", cm).eval()
    ctxm.heads["sent_accuracy"].load_state_dict(base.heads["sent_accuracy"].state_dict())
    ctxm.alpha["sent_accuracy"].data.copy_(base.alpha["sent_accuracy"].data)
    assert ctxm.heads["phone_score"][0].in_features == base.heads["phone_score"][0].in_features + 16
    assert ctxm.heads["word_accuracy"][0].in_features == base.heads["word_accuracy"][0].in_features + 16
    assert ctxm.heads["sent_accuracy"][0].in_features == base.heads["sent_accuracy"][0].in_features
    assert "ctx" in ctxm.alpha and set(ctxm.layer_weights()) == set(md.names)
    x, lens, spans, rows, side, _ = _batch(md, cd)
    with torch.no_grad():
        o = ctxm(x, lens, spans, side)
        ref = base(x, lens, spans, side)
    for n in md.names:
        assert o[n].shape == ref[n].shape == (len(rows[n]), 1 if md.tasks[n].kind == "reg" else len(md.tasks[n].labels))
    torch.testing.assert_close(o["sent_accuracy"], ref["sent_accuracy"])             # the sentence head does not see the context


def test_gradients_of_the_phone_and_word_heads_reach_the_context_but_the_sentence_head_does_not(world_w):
    torch = pytest.importorskip("torch")
    md = _md(world_w)
    cm, cd = _ctx(md)
    model = mt.build_mt_model_class()(_tiny_encoder(), [0, 1, 2, 3], _specs(md), "mlp", 8, 0.0, "per_head", cm)
    x, lens, spans, rows, side, _ = _batch(md, cd)

    def grads(name):
        model.zero_grad()
        model(x, lens, spans, side)[name].sum().backward()
        return {n: p.grad is not None and float(p.grad.abs().sum()) > 0 for n, p in model.named_parameters()}

    for n in ("phone_score", "word_accuracy", "phone_mispron_t1.0"):
        g = grads(n)
        assert g["ctx.proj.0.weight"] and g["alpha.ctx"] and g["ctx.enc.layers.0.linear1.weight"], n
    g = grads("sent_accuracy")
    assert not g["ctx.proj.0.weight"] and not g["alpha.ctx"]


def test_a_neighbouring_phone_changes_the_score_only_with_the_context_head(world_w):
    torch = pytest.importorskip("torch")
    md = _md(world_w)
    cm, cd = _ctx(md)
    MT = mt.build_mt_model_class()
    enc = _tiny_encoder()
    enc.eval()
    x, lens, spans, rows, side, _ = _batch(md, cd, n=1)
    side2 = {k: (v.clone() if v is not None else v) for k, v in side.items()}
    side2["phone_score"][3] += 5.0                                                    # last phone of the utterance: its LOCAL features change
    for model, expect_change in ((MT(enc, [0, 1, 2, 3], _specs(md), "mlp", 8, 0.0).eval(), False),
                                  (MT(enc, [0, 1, 2, 3], _specs(md), "mlp", 8, 0.0, "per_head", cm).eval(), True)):
        with torch.no_grad():
            a, b = model(x, lens, spans, side)["phone_score"], model(x, lens, spans, side2)["phone_score"]
        changed = not torch.allclose(a[0], b[0], atol=1e-6)                            # the FIRST phone's score
        assert changed == expect_change


def test_extras_enter_the_phone_tokens(world_w):
    torch = pytest.importorskip("torch")
    md = _md(world_w)
    n_rows = len(md.td["phone_score"].meta)
    extra = torch.randn(n_rows, 2)
    cm, cd = _ctx(md, 2, extra)
    model = mt.build_mt_model_class()(_tiny_encoder(), [0, 1, 2, 3], _specs(md), "mlp", 8, 0.0, "per_head", cm).eval()
    assert model.ctx.proj[0].in_features == 32 + md.td["phone_score"].side.shape[1] + 2
    x, lens, spans, rows, side, _ = _batch(md, cd)
    with torch.no_grad():
        a = model(x, lens, spans, side)["phone_score"]
        side["_ctx_extra"] = side["_ctx_extra"] + 3.0
        b = model(x, lens, spans, side)["phone_score"]
    assert not torch.allclose(a, b, atol=1e-6)


def test_param_groups_include_the_context_once_and_a_run_group_style_step_trains(world_w):
    torch = pytest.importorskip("torch")
    md = _md(world_w)
    cm, cd = _ctx(md)
    model = mt.build_mt_model_class()(_tiny_encoder(), [0, 1, 2, 3], _specs(md), "mlp", 8, 0.0, "per_head", cm)
    groups = mt.param_groups_mt(model, ft.load_config()["train"])
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len([p for p in model.parameters() if p.requires_grad])
    head_ids = {id(p) for g in groups if g["kind"] == "head" for p in g["params"]}
    assert all(id(p) in head_ids for n, p in model.named_parameters() if n.startswith("ctx."))
    opt = torch.optim.AdamW(groups)
    x, lens, spans, rows, side, _ = _batch(md, cd)
    y = torch.randn(len(rows["phone_score"]))
    before = model.ctx.proj[0].weight.detach().clone()
    loss = (model(x, lens, spans, side)["phone_score"].squeeze(-1) - y).pow(2).mean()
    loss.backward()
    opt.step()
    assert not torch.allclose(before, model.ctx.proj[0].weight)


def test_variant_configs_resolve_and_keep_the_mt_gn15_recipe():
    base, a = mt.load_config("gradnorm_a15"), mt.load_config("ctx")
    assert a["train"]["loss"]["scheme"] == "gradnorm" and a["train"]["loss"]["alpha"] == 1.5 and a["train"] == base["train"]
    assert CH.ctx_settings(a["model"])["gop"] is False and CH.ctx_settings(mt.load_config("ctxgop")["model"])["gop"] is True
    assert CH.ctx_settings(base["model"]) is None


# ---- a whole job -------------------------------------------------------------- #
def _cfg(world, ctx_gop: bool):
    from test_multitask import _mt_cfg
    cfg = _mt_cfg(world)
    cfg["train"]["loss"] = {**cfg["train"]["loss"], "scheme": "gradnorm", "alpha": 1.5}
    cfg["model"]["ctx"] = {"d": 16, "layers": 1, "heads": 4, "dropout": 0.0, "max_len": 32, "gop": ctx_gop}
    return cfg


def _check_job(cfg, md, tag):
    for n in md.names:
        d = np.load(mt.job_file(cfg, tag, n, 0, 0), allow_pickle=True)
        us = md.utt_split(0)
        np.testing.assert_array_equal(d["val_rows"], np.sort(md.rows(n, us["val"])))
        assert np.isfinite(d["hist_val_primary"]).all() and len(d["layer_weights"]) == 4
    assert mt.ckpt_file(cfg, tag, "so762", 0, 0).exists()


def test_run_group_with_the_context_head_writes_single_task_compatible_files(world_w):
    pytest.importorskip("torch")
    cfg = _cfg(world_w, False)
    md = _md(world_w)
    mt.run_group("so762", md, {"load": lambda m: (_tiny_encoder(0), False)}, cfg, "c", 0, 0, "cpu", log=lambda *a: None)
    _check_job(cfg, md, "c")
    sd = __import__("torch").load(mt.ckpt_file(cfg, "c", "so762", 0, 0))
    assert any(k.startswith("ctx.") for k in sd) and "alpha.ctx" in sd


def test_run_group_with_gop_extras_reads_the_recognizer_files(world_w, monkeypatch):
    pytest.importorskip("torch")
    md = _md(world_w)
    pm = md.td["phone_score"].meta
    rng = np.random.default_rng(3)
    d = world_w / "gop"
    d.mkdir()
    t = pm[["utt_id", "word_idx", "phone_idx"]].copy()
    # the synthetic utt ids are 's00_u0'; the recognizer files use integer ids, so map each synthetic id to an integer for both sides of the merge
    ids = {u: i + 1 for i, u in enumerate(pd.unique(pm["utt_id"]))}
    t["utt_id"] = t["utt_id"].map(ids)
    t["outcome"] = rng.choice(["match", "substitution", "deletion"], len(t))
    t["gop_mean"] = rng.standard_normal(len(t))
    for split in ("train", "val", "test"):
        t.to_csv(d / f"lv60__so762_{split}__phones.csv.gz", index=False)
    monkeypatch.setenv("S11_GOP_DIR", str(d))
    monkeypatch.setattr(CH, "gop_extras", lambda meta, tables, fill_rows=None, max_missing=0.01: _gop_with_ids(meta, tables, fill_rows, ids))
    cfg = _cfg(world_w, True)
    mt.run_group("so762", md, {"load": lambda m: (_tiny_encoder(0), False)}, cfg, "g", 0, 0, "cpu", log=lambda *a: None)
    _check_job(cfg, md, "g")


def _gop_with_ids(meta, tables, fill_rows, ids):
    meta = meta.copy()
    meta["utt_id"] = meta["utt_id"].map(ids)
    return _REAL_GOP(meta, tables, fill_rows)


_REAL_GOP = CH.gop_extras


def test_word_phone_only_group_with_context_runs_and_screen_reads_it(world_w):
    pytest.importorskip("torch")
    md = mt.MTData([_task(n) for n in ("word_accuracy", "phone_score", "phone_mispron_t1.0")], False, split_csv=world_w / "speakers.csv")
    cfg = _cfg(world_w, False)
    mt.run_group("so762", md, {"load": lambda m: (_tiny_encoder(0), False)}, cfg, "wp", 0, 0, "cpu", log=lambda *a: None)
    from src.evaluation import s11_ctx_screen as S
    assert S.seeds_of(mt.job_file(cfg, "wp", "word_accuracy", 0, 0).parents[3], "wp", S.WP_HEADS) == {0}


# ---- US 11.6: CCC loss -------------------------------------------------------- #
def test_ccc_loss_matches_the_numpy_definition_and_penalises_compression():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    y = rng.standard_normal(500)
    p = 0.3 * y + 0.2 * rng.standard_normal(500) + 0.1
    ccc = 2 * np.cov(y, p, bias=True)[0, 1] / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)
    assert float(mt.ccc_loss(torch.tensor(p), torch.tensor(y))) == pytest.approx(1 - ccc, abs=1e-6)
    assert float(mt.ccc_loss(torch.tensor(y), torch.tensor(y))) == pytest.approx(0.0, abs=1e-6)
    # same PCC, same direction: the compressed predictor has the larger loss
    wide, narrow = y + 0.3 * rng.standard_normal(500), 0.3 * (y + 0.3 * rng.standard_normal(500))
    assert float(mt.ccc_loss(torch.tensor(narrow), torch.tensor(y))) > float(mt.ccc_loss(torch.tensor(wide), torch.tensor(y)))


def test_ccc_variants_resolve_and_keep_the_recipe():
    c = mt.load_config("ccc")
    assert c["train"]["ccc"] == {"heads": ["word_accuracy", "phone_score"], "lam": 0.5} and c["train"]["loss"]["alpha"] == 1.5 and CH.ctx_settings(c["model"]) is None
    d = mt.load_config("ctxgop_wp_ccc")
    assert d["groups"]["so762"]["tasks"] == ["word_accuracy", "phone_score", "phone_mispron_t1.0"] and CH.ctx_settings(d["model"])["gop"] is True and d["train"]["ccc"]["lam"] == 0.5
    assert "ccc" not in mt.load_config("gradnorm_a15")["train"]


def test_run_group_with_ccc_changes_the_training_signal_and_writes_files(world_w):
    pytest.importorskip("torch")
    md = _md(world_w)
    base = _cfg(world_w, False)
    base["model"].pop("ctx")
    cc = {**base, "train": {**base["train"], "ccc": {"heads": ["word_accuracy", "phone_score"], "lam": 0.5}}}
    cache = {"load": lambda m: (_tiny_encoder(0), False)}
    mt.run_group("so762", md, cache, base, "c0", 0, 0, "cpu", log=lambda *a: None)
    mt.run_group("so762", md, cache, cc, "c1", 0, 0, "cpu", log=lambda *a: None)
    a = np.load(mt.job_file(base, "c0", "word_accuracy", 0, 0), allow_pickle=True)
    b = np.load(mt.job_file(cc, "c1", "word_accuracy", 0, 0), allow_pickle=True)
    assert np.isfinite(b["hist_val_primary"]).all() and not np.allclose(a["val_pred"], b["val_pred"])      # the extra term changed the fit
    sent = np.load(mt.job_file(cc, "c1", "sent_accuracy", 0, 0), allow_pickle=True)
    assert np.isfinite(sent["val_score"])
