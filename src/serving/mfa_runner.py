from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf

from src.serving.aligner import words_from_textgrid
from src.serving.audio import SAMPLE_RATE
from src.serving.errors import AlignmentError, ConfigurationError
from src.serving.prompts import Prompt, PromptBank
from src.serving.settings import Settings

Runner = Callable[..., subprocess.CompletedProcess]


class MfaAligner:
    def __init__(self, bank: PromptBank, settings: Settings, runner: Runner = subprocess.run):
        self._settings = settings
        self._run = runner
        settings.work_dir.mkdir(parents=True, exist_ok=True)
        self._dictionary = settings.work_dir / "prompts.dict"
        self._dictionary.write_text("\n".join(bank.dictionary_lines()) + "\n")

    def align(self, samples: np.ndarray, prompt: Prompt) -> list[dict]:
        with tempfile.TemporaryDirectory(dir=self._settings.work_dir) as workspace:
            wav, transcript, textgrid = (Path(workspace) / name for name in ("utt.wav", "utt.lab", "utt.TextGrid"))
            sf.write(wav, samples, SAMPLE_RATE, subtype="PCM_16")
            transcript.write_text(prompt.transcript + "\n")
            self._execute(self.command(wav, transcript, textgrid))
            if not textgrid.exists():
                raise AlignmentError("The aligner produced no output.")
            return words_from_textgrid(textgrid, prompt.canonical)

    def command(self, wav: Path, transcript: Path, textgrid: Path) -> list[str]:
        settings = self._settings
        return [
            "mfa", "align_one", str(wav), str(transcript), str(self._dictionary), settings.mfa_acoustic_model, str(textgrid),
            "--beam", str(settings.mfa_beam), "--retry_beam", str(settings.mfa_retry_beam),
        ]

    def _execute(self, command: list[str]) -> None:
        try:
            result = self._run(command, capture_output=True, text=True, timeout=self._settings.mfa_timeout_s)
        except FileNotFoundError:
            raise ConfigurationError("The 'mfa' command was not found; activate the environment that has Montreal Forced Aligner.") from None
        except subprocess.TimeoutExpired:
            raise AlignmentError("Aligning the recording took too long.") from None
        if result.returncode != 0:
            raise AlignmentError("The recording could not be aligned to the sentence.")
