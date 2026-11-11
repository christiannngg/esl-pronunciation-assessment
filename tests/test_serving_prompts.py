import re

import pytest

from src.serving.errors import UnknownPromptError
from src.serving.prompts import Prompt, PromptBank, PromptWord
from src.serving.settings import Settings

TOKEN = re.compile(r"^[a-z']+__\d+$")


@pytest.fixture(scope="module")
def bank() -> PromptBank:
    return PromptBank.from_file(Settings().prompts)


def prompt(prompt_id: str, *words: PromptWord) -> Prompt:
    return Prompt(prompt_id, "text", tuple(words))


def test_bank_has_sixteen_prompts_with_unique_ids(bank):
    ids = [p.id for p in bank]
    assert len(bank) == 16
    assert len(set(ids)) == 16


def test_every_word_has_a_token_and_phones(bank):
    for p in bank:
        assert p.words
        assert all(TOKEN.match(w.token) and w.phones for w in p.words)


def test_transcript_joins_tokens(bank):
    first = bank.get("p01")
    assert first.transcript == " ".join(w.token for w in first.words)


def test_canonical_lists_text_and_phones(bank):
    word = bank.get("p01").canonical[0]
    assert set(word) == {"text", "phones"}
    assert isinstance(word["phones"], list)


def test_dictionary_lines_are_sorted_unique_and_tab_separated(bank):
    lines = bank.dictionary_lines()
    tokens = [line.split("\t")[0] for line in lines]
    assert tokens == sorted(set(tokens))
    assert all(len(line.split("\t")) == 2 for line in lines)


def test_unknown_prompt_raises(bank):
    with pytest.raises(UnknownPromptError):
        bank.get("nope")


def test_duplicate_ids_are_rejected():
    word = PromptWord("a", "a__0", ("AH0",))
    with pytest.raises(ValueError, match="unique"):
        PromptBank([prompt("p1", word), prompt("p1", word)])


def test_conflicting_pronunciations_for_a_token_are_rejected():
    first = PromptWord("a", "a__0", ("AH0",))
    second = PromptWord("a", "a__0", ("EY0",))
    with pytest.raises(ValueError, match="conflicting"):
        PromptBank([prompt("p1", first), prompt("p2", second)])
