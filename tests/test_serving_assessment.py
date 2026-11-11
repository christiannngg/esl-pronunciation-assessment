import threading

import pytest

from src.serving.assessment import build_assessment
from src.serving.audio import AUDIO_CLIPPED, PreparedAudio
from src.serving.errors import AudioError, ScoringError, UnknownPromptError
from src.serving.prompts import PromptBank
from src.serving.schemas import Timings
from src.serving.settings import Settings
from tests.serving_support import FakeAligner, FakeScorer, aligned_words, make_service, noise

TIMINGS = Timings(decode_s=0.1, align_s=0.2, score_s=0.3)


@pytest.fixture(scope="module")
def prompt():
    return PromptBank.from_file(Settings().prompts).get("p01")


def assessment(prompt, warnings=()):
    words = aligned_words(prompt)
    audio = PreparedAudio(noise(1.0), 1.23456, tuple(warnings))
    return build_assessment(prompt, audio, words, FakeScorer().predict(audio.samples, words), TIMINGS)


def test_every_word_and_phone_is_reported_in_order(prompt):
    result = assessment(prompt)
    assert [w.text for w in result.words] == [w.text for w in prompt.words]
    assert [len(w.phones) for w in result.words] == [len(w.phones) for w in prompt.words]


def test_scores_are_clipped_to_their_label_ranges(prompt):
    result = assessment(prompt)
    assert result.sentence.total == 10.0
    assert result.words[0].accuracy == 0.0
    assert result.words[0].phones[0].score == 2.0


def test_mispronunciation_flag_and_probability_are_passed_through(prompt):
    second_phone = assessment(prompt).words[0].phones[1]
    assert second_phone.flagged is True
    assert second_phone.mispronunciation_probability == 0.9


def test_duration_is_rounded_and_warnings_are_kept(prompt):
    result = assessment(prompt, warnings=[AUDIO_CLIPPED])
    assert result.duration_s == 1.235
    assert result.warnings == [AUDIO_CLIPPED]
    assert result.timings == TIMINGS


def test_model_output_that_does_not_match_the_alignment_is_an_error(prompt):
    words = aligned_words(prompt)
    prediction = FakeScorer().predict(noise(1.0), words)
    prediction["phones"].pop()
    with pytest.raises(ScoringError):
        build_assessment(prompt, PreparedAudio(noise(1.0), 1.0, ()), words, prediction, TIMINGS)


def test_service_aligns_and_scores_the_decoded_recording():
    aligner, scorer = FakeAligner(), FakeScorer()
    result = make_service(aligner=aligner, scorer=scorer).assess(b"audio", "p02")
    assert result.prompt_id == "p02"
    assert aligner.calls == ["p02"]
    assert scorer.calls == 1


def test_unknown_prompt_is_rejected_before_any_audio_work():
    def decoder(payload):
        raise AssertionError("audio must not be touched")

    with pytest.raises(UnknownPromptError):
        make_service(decoder=decoder).assess(b"audio", "nope")


def test_audio_errors_stop_the_pipeline_before_alignment():
    aligner = FakeAligner()
    with pytest.raises(AudioError):
        make_service(samples=noise(0.2), aligner=aligner).assess(b"audio", "p01")
    assert aligner.calls == []


def test_concurrent_requests_are_processed_one_at_a_time():
    aligner = FakeAligner(delay_s=0.05)
    service = make_service(aligner=aligner)
    threads = [threading.Thread(target=service.assess, args=(b"audio", "p01")) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(aligner.calls) == 4
    assert aligner.max_active == 1
