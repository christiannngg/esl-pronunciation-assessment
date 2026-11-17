from __future__ import annotations

import logging
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from src.preprocessing.audio import AudioQC, process_array
from src.serving.errors import AudioError, ConfigurationError
from src.serving.settings import Settings

SAMPLE_RATE = 16_000
logger = logging.getLogger(__name__)
AUDIO_CLIPPED = "audio_clipped"

Decoder = Callable[[bytes], np.ndarray]


@dataclass(frozen=True)
class PreparedAudio:
    samples: np.ndarray
    duration_s: float
    warnings: tuple[str, ...]


def decode_with_ffmpeg(payload: bytes, timeout_s: float) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".media") as recording:
        recording.write(payload)
        recording.flush()
        command = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", recording.name, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1",
        ]
        try:
            result = subprocess.run(command, capture_output=True, timeout=timeout_s, check=False)
        except FileNotFoundError:
            raise ConfigurationError("ffmpeg is not installed on the server.") from None
        except subprocess.TimeoutExpired:
            raise AudioError("Decoding the recording took too long.") from None
    if result.returncode != 0 or not result.stdout:
        logger.warning("ffmpeg failed (exit %s): %s", result.returncode, result.stderr.decode(errors="replace").strip()[-500:])
        raise AudioError("The recording could not be decoded.")
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


class AudioPreparer:
    def __init__(self, settings: Settings, decoder: Decoder | None = None):
        self._settings = settings
        self._decode = decoder or (lambda payload: decode_with_ffmpeg(payload, settings.ffmpeg_timeout_s))

    def prepare(self, payload: bytes) -> PreparedAudio:
        if not payload:
            raise AudioError("The recording is empty.")
        samples, quality = process_array(self._decode(payload), SAMPLE_RATE)
        self._validate(quality)
        return PreparedAudio(samples, quality.duration_s, self._warnings(quality))

    def _validate(self, quality: AudioQC) -> None:
        if quality.flag_empty or quality.flag_low_level:
            raise AudioError("The recording is silent or too quiet.")
        if quality.duration_s < self._settings.min_duration_s:
            raise AudioError("The recording is too short.")
        if quality.duration_s > self._settings.max_duration_s:
            raise AudioError(f"The recording is longer than {self._settings.max_duration_s:.0f} seconds.")

    @staticmethod
    def _warnings(quality: AudioQC) -> tuple[str, ...]:
        return (AUDIO_CLIPPED,) if quality.flag_clipped else ()
