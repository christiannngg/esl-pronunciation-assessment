"""A missing serving checkpoint must fail with an instruction, not a bare torch traceback."""
import pytest

from src.serving.settings import require_checkpoint


def test_missing_checkpoint_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError) as e:
        require_checkpoint(tmp_path / "nope.pt")
    msg = str(e.value)
    assert "nope.pt" in msg and "ESL_CHECKPOINT" in msg and "README" in msg
    assert "results/models/multitask/mt63_gradnorm_a15/so762/fold0_seed0.pt" in msg


def test_existing_checkpoint_is_returned(tmp_path):
    f = tmp_path / "ok.pt"
    f.write_bytes(b"x")
    assert require_checkpoint(f) == f
