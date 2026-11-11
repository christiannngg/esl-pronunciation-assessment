import subprocess
from pathlib import Path

import pytest

from src.serving.errors import AlignmentError, ConfigurationError
from src.serving.mfa_runner import MfaAligner
from src.serving.prompts import PromptBank
from src.serving.settings import Settings
from tests.serving_support import noise, textgrid_for

TEXTGRID_ARGUMENT = 6


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(work_dir=tmp_path / "work")


@pytest.fixture(scope="module")
def bank() -> PromptBank:
    return PromptBank.from_file(Settings().prompts)


def completed(returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], returncode, "", "")


def runner_writing(text: str):
    def run(command, **kwargs):
        Path(command[TEXTGRID_ARGUMENT]).write_text(text)
        return completed()

    return run


def leftovers(settings: Settings) -> list[str]:
    return sorted(path.name for path in settings.work_dir.iterdir())


def test_dictionary_lists_every_prompt_token(bank, settings):
    MfaAligner(bank, settings, runner=runner_writing(""))
    written = (settings.work_dir / "prompts.dict").read_text().splitlines()
    assert written == bank.dictionary_lines()


def test_command_uses_the_training_alignment_settings(bank, settings):
    aligner = MfaAligner(bank, settings)
    command = aligner.command(Path("a.wav"), Path("a.lab"), Path("a.TextGrid"))
    assert command[:3] == ["mfa", "align_one", "a.wav"]
    assert command[TEXTGRID_ARGUMENT] == "a.TextGrid"
    assert command[5] == "english_us_arpa"
    assert command[-4:] == ["--beam", "100", "--retry_beam", "400"]


def test_successful_alignment_returns_words_with_boundaries(bank, settings):
    prompt = bank.get("p01")
    aligner = MfaAligner(bank, settings, runner=runner_writing(textgrid_for(prompt)))
    words = aligner.align(noise(3.0), prompt)
    assert [w["word"] for w in words] == [w.text for w in prompt.words]
    assert all(p["end"] > p["start"] for w in words for p in w["phones"])


def test_workspace_is_removed_after_success(bank, settings):
    prompt = bank.get("p01")
    MfaAligner(bank, settings, runner=runner_writing(textgrid_for(prompt))).align(noise(3.0), prompt)
    assert leftovers(settings) == ["prompts.dict"]


def test_workspace_is_removed_after_failure(bank, settings):
    aligner = MfaAligner(bank, settings, runner=lambda command, **kwargs: completed(returncode=1))
    with pytest.raises(AlignmentError):
        aligner.align(noise(3.0), bank.get("p01"))
    assert leftovers(settings) == ["prompts.dict"]


def test_missing_output_is_an_alignment_error(bank, settings):
    aligner = MfaAligner(bank, settings, runner=lambda command, **kwargs: completed())
    with pytest.raises(AlignmentError, match="no output"):
        aligner.align(noise(3.0), bank.get("p01"))


def test_timeout_is_an_alignment_error(bank, settings):
    def run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 1)

    with pytest.raises(AlignmentError, match="too long"):
        MfaAligner(bank, settings, runner=run).align(noise(3.0), bank.get("p01"))


def test_missing_mfa_executable_is_a_configuration_error(bank, settings):
    def run(command, **kwargs):
        raise FileNotFoundError

    with pytest.raises(ConfigurationError, match="mfa"):
        MfaAligner(bank, settings, runner=run).align(noise(3.0), bank.get("p01"))


def test_textgrid_that_does_not_match_the_sentence_is_rejected(bank, settings):
    prompt = bank.get("p01")
    wrong = textgrid_for(prompt, word_override={0: "banana__0"})
    with pytest.raises(AlignmentError, match="does not match the sentence"):
        MfaAligner(bank, settings, runner=runner_writing(wrong)).align(noise(3.0), prompt)
