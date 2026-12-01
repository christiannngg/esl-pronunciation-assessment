import pytest
from fastapi.testclient import TestClient

from src.serving.api import create_app
from src.serving.audio import AudioPreparer
from src.serving.errors import AlignmentError
from src.serving.settings import Settings
from tests.serving_support import FakeAligner, FakeBaseline, FakeRecognizer, FakeScorer, fixed_decoder, make_service, noise

ORIGIN = "http://localhost:5173"


class FailingAligner(FakeAligner):
    def align(self, samples, prompt):
        raise AlignmentError("The recording could not be aligned to the sentence.")


def client_for(service=None, settings: Settings | None = None) -> TestClient:
    settings = settings or Settings()
    return TestClient(create_app(service=service or make_service(settings=settings), settings=settings))


def upload(client: TestClient, prompt_id: str = "p01", payload: bytes = b"audio"):
    return client.post("/assess", files={"audio": ("recording.webm", payload, "audio/webm")}, data={"prompt_id": prompt_id})


@pytest.fixture
def client():
    with client_for() as running:
        yield running


def test_health_reports_the_model(client):
    assert client.get("/health").json() == {"status": "ok", "model": "fake-model"}


def test_prompts_are_listed_with_ids_and_text(client):
    prompts = client.get("/prompts").json()
    assert len(prompts) == 16
    assert set(prompts[0]) == {"id", "text"}


def test_assess_returns_feedback_for_the_recording(client):
    response = upload(client)
    body = response.json()
    assert response.status_code == 200
    assert body["prompt_id"] == "p01"
    assert set(body) == {"prompt_id", "duration_s", "sentence", "words", "warnings", "timings", "decision", "baseline"}
    assert body["baseline"] is None
    assert body["words"][0]["phones"][0]["heard_outcome"] is None
    assert body["words"][0]["phones"][1]["flagged"] is True


def test_unknown_prompt_is_a_404_with_an_error_body(client):
    response = upload(client, prompt_id="nope")
    assert response.status_code == 404
    assert response.json()["error"] == "unknown_prompt"


def test_invalid_audio_is_a_422(client):
    service = make_service(samples=noise(0.2))
    with client_for(service) as short_audio_client:
        response = upload(short_audio_client)
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_audio"


def test_alignment_failure_is_a_422_and_never_returns_scores():
    with client_for(make_service(aligner=FailingAligner())) as failing:
        response = upload(failing)
    assert response.status_code == 422
    assert response.json() == {"error": "alignment_failed", "message": "The recording could not be aligned to the sentence."}


def test_oversized_upload_is_a_413():
    settings = Settings(max_upload_bytes=10)
    with client_for(settings=settings) as small_limit:
        response = upload(small_limit, payload=b"x" * 11)
    assert response.status_code == 413
    assert response.json()["error"] == "upload_too_large"


def test_missing_prompt_id_is_rejected(client):
    response = client.post("/assess", files={"audio": ("recording.webm", b"audio", "audio/webm")})
    assert response.status_code == 422


def test_frontend_origin_is_allowed_by_cors(client):
    response = client.options("/assess", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST"})
    assert response.headers["access-control-allow-origin"] == ORIGIN


def test_other_origins_are_not_allowed(client):
    response = client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in response.headers


def upload_compare(client: TestClient, compare: str):
    return client.post("/assess", params={"compare": compare}, files={"audio": ("recording.webm", b"audio", "audio/webm")}, data={"prompt_id": "p01"})


def test_compare_baseline_returns_both_systems_for_the_same_words():
    with client_for(make_service(baseline=FakeBaseline())) as compared:
        body = upload_compare(compared, "baseline").json()
    assert body["sentence"]["accuracy"] == 7.0 and body["baseline"]["sentence"]["accuracy"] == 5.0
    assert body["baseline"]["label"] == "fake baseline"
    assert [w["text"] for w in body["baseline"]["words"]] == [w["text"] for w in body["words"]]
    assert [len(w["phones"]) for w in body["baseline"]["words"]] == [len(w["phones"]) for w in body["words"]]
    assert body["baseline"]["words"][0]["accuracy"] == 6.0          # the pretrained model's -0.5 is clipped to 0, the baseline's own value is kept
    assert body["words"][0]["accuracy"] == 0.0


def test_without_compare_the_baseline_is_not_run():
    baseline = FakeBaseline()
    with client_for(make_service(baseline=baseline)) as plain:
        body = upload(plain).json()
    assert body["baseline"] is None and baseline.calls == 0


def test_compare_without_a_loaded_baseline_is_a_clear_400(client):
    response = upload_compare(client, "baseline")
    assert response.status_code == 400
    assert response.json()["error"] == "compare_unavailable"


def test_an_unknown_comparison_is_a_400():
    with client_for(make_service(baseline=FakeBaseline())) as compared:
        assert upload_compare(compared, "gpt").status_code == 400


def test_heard_as_is_informational_and_only_a_substitution_names_a_sound():
    with client_for(make_service(recognizer=FakeRecognizer())) as heard:
        body = upload(heard).json()
    phones = [p for w in body["words"] for p in w["phones"]]
    assert (phones[1]["heard_outcome"], phones[1]["heard"]) == ("substitution", "D")
    assert (phones[2]["heard_outcome"], phones[2]["heard"]) == ("deletion", None)
    assert (phones[0]["heard_outcome"], phones[0]["heard"]) == ("match", None)
    plain = upload(client_for(make_service()).__enter__()).json()
    plain_phones = [p for w in plain["words"] for p in w["phones"]]
    assert [p["flagged"] for p in phones] == [p["flagged"] for p in plain_phones]
    assert [p["score"] for p in phones] == [p["score"] for p in plain_phones]
