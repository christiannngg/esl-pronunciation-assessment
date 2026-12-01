"""US 11.7: the serving-time baseline features equal the stored training tables for real SpeechOcean762 utterances.

Needs the processed alignments, the audio and the US 3.1 / 3.3 tables (the Mac or the lab); skipped elsewhere. The first training utterances are used.
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("librosa")
from src.features.aggregate import load_table, tables_dir
from src.features.mfcc import audio_path
from src.serving import baseline_features as BF
from src.utils.paths import get_data_root

N_UTT = 3
TOL = 2e-3


def _inputs():
    ali = get_data_root() / "processed" / "alignments"
    needed = [ali / "so762_words.csv.gz", ali / "so762_phones.csv.gz"] + [tables_dir() / f"{t}{s}" for t in ("so762_sentence", "so762_word", "so762_phone", "so762_sentence_pros", "so762_word_pros", "so762_phone_pros") for s in ("_X.npy", "_meta.csv.gz")]
    if not all(p.exists() for p in needed):
        pytest.skip("alignments / feature tables not available here")
    return ali


@pytest.fixture(scope="module")
def utterances():
    import soundfile as sf
    ali = _inputs()
    W = pd.read_csv(ali / "so762_words.csv.gz", dtype={"utt_id": str}).sort_values(["utt_id", "word_idx"])
    P = pd.read_csv(ali / "so762_phones.csv.gz", dtype={"utt_id": str}).sort_values(["utt_id", "word_idx", "phone_idx"])
    out = []
    for u in W["utt_id"].drop_duplicates().head(N_UTT):
        words = []
        for w in W[W.utt_id == u].itertuples():
            ph = P[(P.utt_id == u) & (P.word_idx == w.word_idx)]
            words.append({"word": w.word, "start": w.start, "end": w.end, "phones": [{"phone": p.phone, "start": p.start, "end": p.end} for p in ph.itertuples()]})
        y, _ = sf.read(audio_path("so762", u), dtype="float32")
        out.append((u, words, BF.prosody_tracks(y)))
    return out


def _rows(table, utt):
    X, meta, _ = load_table(table)
    return X[(meta["utt_id"] == utt).to_numpy()]


@pytest.mark.parametrize("table", ["so762_sentence", "so762_word", "so762_phone"])
def test_mfcc_blocks_match_the_stored_tables(utterances, table):
    for utt, words, (F, T) in utterances:
        built = {"so762_sentence": lambda: BF.sentence_row(F, T, words)[0][None], "so762_word": lambda: BF.word_rows(F, T, words)[0],
                 "so762_phone": lambda: BF.phone_rows(F, T, words)[0]}[table]()
        stored = _rows(table, utt)
        assert built.shape == stored.shape, (utt, built.shape, stored.shape)
        assert np.allclose(built, stored, atol=TOL, rtol=1e-3), (utt, table, float(np.abs(built - stored).max()))


@pytest.mark.parametrize("table", ["so762_sentence", "so762_word", "so762_phone"])
def test_prosody_blocks_match_the_stored_tables(utterances, table):
    for utt, words, (F, T) in utterances:
        built = {"so762_sentence": lambda: BF.sentence_row(F, T, words)[1][None], "so762_word": lambda: BF.word_rows(F, T, words)[1],
                 "so762_phone": lambda: BF.phone_rows(F, T, words)[1]}[table]()
        stored = _rows(table + "_pros", utt)
        assert built.shape == stored.shape
        assert np.allclose(built, stored, atol=TOL, rtol=1e-3), (utt, table, float(np.abs(built - stored).max()))
