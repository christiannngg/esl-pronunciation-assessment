import shutil

import numpy as np
import pytest

from src.serving.audio import AUDIO_CLIPPED, AudioPreparer, decode_with_ffmpeg
from src.serving.errors import AudioError
from src.serving.settings import Settings
from tests.serving_support import SAMPLE_RATE, fixed_decoder, noise, wav_bytes

PAYLOAD = b"audio"


def preparer(samples: np.ndarray) -> AudioPreparer:
    return AudioPreparer(Settings(), fixed_decoder(samples))


def test_valid_recording_is_normalised_and_reported():
    prepared = preparer(noise(2.0)).prepare(PAYLOAD)
    assert prepared.duration_s == pytest.approx(2.0, abs=0.01)
    assert np.abs(prepared.samples).max() == pytest.approx(0.95, abs=0.01)
    assert prepared.warnings == ()


def test_empty_payload_is_rejected_before_decoding():
    def fail(payload):
        raise AssertionError("decoder must not run")

    with pytest.raises(AudioError, match="empty"):
        AudioPreparer(Settings(), fail).prepare(b"")


@pytest.mark.parametrize("seconds, message", [(0.3, "too short"), (25.0, "longer than")])
def test_duration_limits(seconds, message):
    with pytest.raises(AudioError, match=message):
        preparer(noise(seconds)).prepare(PAYLOAD)


@pytest.mark.parametrize("samples", [np.zeros(2 * SAMPLE_RATE, np.float32), noise(2.0, amplitude=0.001)])
def test_silent_or_very_quiet_recordings_are_rejected(samples):
    with pytest.raises(AudioError, match="silent or too quiet"):
        preparer(samples).prepare(PAYLOAD)


def test_clipped_recording_is_accepted_with_a_warning():
    clipped = np.clip(noise(2.0, amplitude=3.0), -1.0, 1.0)
    prepared = preparer(clipped).prepare(PAYLOAD)
    assert prepared.warnings == (AUDIO_CLIPPED,)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
class TestFfmpegDecoding:
    def test_wav_is_decoded_to_16k_mono_floats(self):
        samples = decode_with_ffmpeg(wav_bytes(noise(1.0)), timeout_s=20)
        assert samples.dtype == np.float32
        assert len(samples) == pytest.approx(SAMPLE_RATE, abs=200)

    def test_garbage_bytes_are_rejected(self):
        with pytest.raises(AudioError, match="could not be decoded"):
            decode_with_ffmpeg(b"this is not audio", timeout_s=20)
