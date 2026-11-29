"""US 11.4: the numpy-only parts of the phoneme-recognizer channel."""
import numpy as np
import pytest

from src.features import phone_recognizer as PR


def test_every_mapped_symbol_is_a_39_phone_arpabet_symbol():
    for tok, seq in PR.IPA_TO_ARPABET.items():
        assert 1 <= len(seq) <= 2, tok
        assert set(seq) <= PR.ARPABET39, (tok, seq)


def test_every_canonical_phone_is_reachable_from_some_token():
    reach = {p for seq in PR.IPA_TO_ARPABET.values() for p in seq}
    assert reach == PR.ARPABET39, sorted(PR.ARPABET39 - reach)


@pytest.mark.parametrize("tok,expected", [
    ("ð", ("DH",)), ("θ", ("TH",)), ("tʃ", ("CH",)), ("dʒ", ("JH",)), ("ɚ", ("ER",)), ("aɪ", ("AY",)), ("oʊ", ("OW",)),
    ("ɑːɹ", ("AA", "R")), ("ɡ", ("G",)), ("g", ("G",)), ("ŋ", ("NG",)), ("ɹ", ("R",)),
])
def test_known_tokens(tok, expected):
    assert PR.to_arpabet(tok) == expected


def test_markers_blank_and_unmapped():
    assert PR.to_arpabet("<pad>") == () and PR.to_arpabet("<s>") == ()
    assert PR.to_arpabet("ʔ") is None and PR.to_arpabet("ɕ") is None
    seq, n_unk = PR.tokens_to_arpabet(["ð", "ɪ", "ʔ", "s"])
    assert seq == ["DH", "IH", "<unk>", "S"] and n_unk == 1


def test_vocab_coverage_reports_unmapped_and_reachable():
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "ð": 22, "ʔ": 80, "ɕ": 74}
    c = PR.vocab_coverage(vocab)
    assert c["markers"] == ["</s>", "<pad>", "<s>"] and c["unmapped"] == ["<unk>", "ɕ", "ʔ"] and c["mapped"] == ["ð"]
    assert "DH" not in c["unreachable_arpabet"] and "TH" in c["unreachable_arpabet"]


def test_decode_ctc_collapses_repeats_and_blanks():
    id2tok = {0: "<pad>", 1: "ð", 2: "ɪ", 3: "s"}
    # blank between two identical ids keeps both
    assert PR.decode_ctc([0, 1, 1, 0, 2, 2, 0, 2, 3, 3], id2tok) == ["ð", "ɪ", "ɪ", "s"]
    assert PR.decode_ctc([0, 0, 0], id2tok) == []


def test_align_identical():
    a = PR.align(["DH", "IH", "S"], ["DH", "IH", "S"])
    assert a["outcome"] == ["match"] * 3 and a["distance"] == 0 and a["insertions"] == [0, 0, 0, 0]


def test_align_substitution_names_what_was_heard():
    a = PR.align(["D", "IH", "S"], ["DH", "IH", "S"])
    assert a["outcome"] == ["substitution", "match", "match"] and a["heard"][0] == "D" and a["distance"] == 1


def test_align_deletion_and_insertion():
    a = PR.align(["IH", "S"], ["DH", "IH", "S"])
    assert a["outcome"] == ["deletion", "match", "match"] and a["heard"][0] is None
    b = PR.align(["DH", "AH", "IH", "S"], ["DH", "IH", "S"])
    assert b["outcome"] == ["match", "match", "match"] and b["insertions"] == [0, 1, 0, 0]


def test_align_prefers_substitution_over_deletion_plus_insertion():
    a = PR.align(["W", "EH", "R", "IY"], ["V", "EH", "R", "IY"])
    assert a["outcome"][0] == "substitution" and a["distance"] == 1


def test_align_counts_add_up():
    rng = np.random.default_rng(0)
    syms = ["AA", "B", "D", "IH", "S", "T"]
    for _ in range(50):
        c = list(rng.choice(syms, rng.integers(1, 8)))
        h = list(rng.choice(syms, rng.integers(0, 9)))
        a = PR.align(h, c)
        n_sub = a["outcome"].count("substitution")
        n_del = a["outcome"].count("deletion")
        assert a["distance"] == n_sub + n_del + sum(a["insertions"])
        assert PR.per(h, c) == pytest.approx(a["distance"] / len(c))
        assert all(o in ("match", "substitution", "deletion") for o in a["outcome"])


def test_empty_cases():
    assert PR.align([], ["AA", "B"])["outcome"] == ["deletion", "deletion"]
    assert PR.align(["AA"], [])["insertions"] == [1]
    assert np.isnan(PR.per(["AA"], []))


def test_is_mismatch():
    assert PR.is_mismatch("substitution") and PR.is_mismatch("deletion") and not PR.is_mismatch("match")


def test_phone_token_ids_include_multi_phone_tokens():
    ids = PR.phone_token_ids({"ð": 22, "ɑːɹ": 68, "ɑ": 59, "ɹ": 27})
    assert ids["DH"] == [22] and sorted(ids["AA"]) == [59, 68] and sorted(ids["R"]) == [27, 68] and ids["TH"] == []


def _post(frames, vocab=5, blank=0):
    p = np.full((frames, vocab), 1e-3)
    p[:, blank] = 1.0 - 1e-3 * (vocab - 1)
    return p


def test_gop_high_when_the_phone_is_there_low_when_it_is_not():
    p = _post(50)
    p[10:12, 1] = 0.9; p[10:12, 0] = 0.1 - 3e-3          # phone token 1 is heard in frames 10-11
    there = PR.gop(p, [1], 0.20, 0.24)
    absent = PR.gop(p, [2], 0.20, 0.24)
    assert there["gop_mean"] > absent["gop_mean"] and there["gop_max"] > absent["gop_max"]
    assert there["gop_max"] == pytest.approx(0.0, abs=0.01) or there["gop_max"] > -0.2


def test_gop_blank_renormalisation_ignores_blank_mass():
    p = _post(20)                                         # blank 0.996: every frame is almost all blank
    s = PR.gop(p, [1], 0.0, 0.1)
    assert s["gop_mean"] == pytest.approx(np.log(0.25 + 1e-8), abs=1e-3)   # the four other tokens share the rest equally


def test_gop_segment_edges():
    p = _post(10)
    assert PR.gop(p, [1], 0.0, 0.0)["n_frames"] == 1             # a zero-length segment still gets one frame
    assert PR.gop(p, [1], 0.19, 5.0)["n_frames"] == 1            # clipped to the utterance end (frame 9 only)
    assert PR.gop(p, [1], 1.0, 2.0)["n_frames"] == 1             # entirely after the end: the last frame
    assert np.isnan(PR.gop(p, [], 0.0, 0.1)["gop_mean"])
    assert np.isnan(PR.gop(np.zeros((0, 5)), [1], 0.0, 0.1)["gop_mean"])


def test_canon_base_strips_stress():
    assert PR.canon_base("IH1") == "IH" and PR.canon_base("dh") == "DH"
