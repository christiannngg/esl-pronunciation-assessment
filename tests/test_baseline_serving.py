"""US 11.7: the baseline's serving-time features, scorer and the recognizer's "heard as" step."""
import numpy as np
import pytest

pytest.importorskip("librosa")
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression

from src.features.phone_recognizer import UNK
from src.serving import baseline_features as BF
from src.serving.assessment import build_assessment
from src.serving.audio import PreparedAudio
from src.serving.baseline import SENTENCE_HEADS, BaselineScorer
from src.serving.errors import ScoringError
from src.serving.heard import heard_from_ids
from src.serving.prompts import PromptBank
from src.serving.schemas import Timings
from src.serving.settings import Settings
from tests.serving_support import aligned_words, noise

SENT_COLS, WORD_COLS, PHONE_COLS = 159 + 22, 162 + 14, 281


@pytest.fixture(scope="module")
def prompt():
    return PromptBank.from_file(Settings().prompts).get("p01")


@pytest.fixture(scope="module")
def words(prompt):
    return aligned_words(prompt)


@pytest.fixture(scope="module")
def tracks(words):
    seconds = words[-1]["end"] + 0.3
    return BF.prosody_tracks(noise(seconds, 0.1))


def test_feature_blocks_have_the_training_table_widths(tracks, words):
    F, T = tracks
    assert F.shape[1] == 39 and T.shape[1] == 3 and len(F) == len(T)
    sm, sp = BF.sentence_row(F, T, words)
    wm, wp = BF.word_rows(F, T, words)
    pm, pp = BF.phone_rows(F, T, words)
    assert (sm.shape, sp.shape) == ((159,), (22,))
    assert wm.shape == (len(words), 162) and wp.shape == (len(words), 14)
    n_ph = sum(len(w["phones"]) for w in words)
    assert pm.shape == (n_ph, PHONE_COLS) and pp.shape == (n_ph, 16)
    assert np.isfinite(np.concatenate([sm, sp, wm.ravel(), wp.ravel(), pm.ravel(), pp.ravel()])).all()


def test_phone_flags_and_one_hot_follow_the_alignment(tracks, words):
    F, T = tracks
    pm, _ = BF.phone_rows(F, T, words)
    flags = pm[:, 156 + 2 + 78: 156 + 2 + 78 + 6]          # has_prev, has_next, word_initial, word_final, n_in_word, is_vowel
    assert flags[0, 0] == 0 and flags[-1, 1] == 0           # no phone before the first, none after the last
    assert flags[0, 2] == 1 and flags[len(words[0]["phones"]) - 1, 3] == 1
    assert (pm[:, -39:].sum(axis=1) == 1).all()             # exactly one canonical phone per row


def fitted_bundle(widths=(SENT_COLS, WORD_COLS, PHONE_COLS)):
    rng = np.random.default_rng(0)
    def rf(w):
        return RandomForestRegressor(n_estimators=3, random_state=0).fit(rng.normal(size=(30, w)), rng.uniform(0, 10, 30))
    flag = LogisticRegression().fit(rng.normal(size=(40, widths[2])), np.arange(40) % 2)
    return {"sentence": {h: rf(widths[0]) for h in SENTENCE_HEADS}, "word": rf(widths[1]), "phone_score": rf(widths[2]), "phone_mispron": flag,
            "phone_threshold": 0.5, "n_features": {"sentence": widths[0], "word": widths[1], "phone": widths[2]}, "label": "test baseline"}


def test_scorer_output_feeds_build_assessment(prompt, words, tracks):
    scorer = BaselineScorer(fitted_bundle(), tracks=lambda samples: tracks)
    audio = PreparedAudio(noise(1.0), 1.0, ())
    prediction = scorer.predict(audio.samples, words)
    result = build_assessment(prompt, audio, words, prediction, Timings(decode_s=0, align_s=0, score_s=0))
    assert [len(w.phones) for w in result.words] == [len(w["phones"]) for w in words]
    assert all(0 <= p.score <= 2 for w in result.words for p in w.phones)
    assert all(p.flagged == (p.mispronunciation_probability > 0.5) for w in result.words for p in w.phones)


def test_a_saved_model_with_other_widths_is_refused_not_misread(words, tracks):
    scorer = BaselineScorer(fitted_bundle((SENT_COLS, WORD_COLS, PHONE_COLS - 1)), tracks=lambda samples: tracks)
    with pytest.raises(ScoringError):
        scorer.predict(noise(1.0), words)


ID2TOK = {0: "<pad>", 1: "p", 2: "ɪ", 3: "t", 4: "ʔ"}


def test_heard_from_ids_marks_match_substitution_and_deletion():
    # recognizer says: p, ɪ (frames repeated, CTC blanks between)  for canonical P IH T  -> T deleted
    ids = [0, 1, 1, 0, 2, 2, 0]
    out = heard_from_ids(ids, ID2TOK, 0, ["P", "IH", "T"])
    assert [o["outcome"] for o in out] == ["match", "match", "deletion"]
    out = heard_from_ids([1, 0, 3, 0, 3], ID2TOK, 0, ["P", "IH", "T"])
    assert [o["outcome"] for o in out] == ["match", "substitution", "match"] and out[1]["heard"] == "T"
    sub = heard_from_ids([1, 0, 3, 0, 3], ID2TOK, 0, ["P", "T"])
    assert sub[1]["outcome"] == "match"


def test_an_unmapped_token_is_heard_as_unk_not_dropped():
    out = heard_from_ids([1, 0, 4, 0, 3], ID2TOK, 0, ["P", "IH", "T"])
    assert out[1] == {"outcome": "substitution", "heard": UNK}
