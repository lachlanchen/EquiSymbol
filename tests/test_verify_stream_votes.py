import pytest
import torch
from research import emit_stream_parallel as old, emit_stream_votes as votes


@pytest.mark.parametrize("module", [old, votes])
def test_signed_check_keeps_actual_derivatives_under_evaluation_mode(module, monkeypatch):
    class Checked(Exception):
        pass

    def analytic(*args):
        assert not torch.is_inference_mode_enabled() and torch.is_grad_enabled()
        assert old.train.check()["max_abs_error"] < 1e-13
        raise Checked

    monkeypatch.setattr(module, "sha", lambda f: "test")
    monkeypatch.setattr(module, "read", lambda f: {"compiled": "test"})
    monkeypatch.setattr(module.train, "manifest", analytic)
    if module is old:
        monkeypatch.setattr(old.data, "closed", lambda x: dict(development=dict(questions=606)))
    with torch.inference_mode(), pytest.raises(Checked):
        module.authenticate(*(["test"] * (6 if module is old else 8)))


def test_terminal_assembly_needs_every_file_even_if_arms_match(tmp_path, monkeypatch):
    monkeypatch.setattr(votes, "FREEZE", tmp_path / "not-existing")
    with pytest.raises((ValueError, FileNotFoundError)):
        votes.recorded(None)
    with pytest.raises((ValueError, FileNotFoundError)):
        votes.recorded("1" * 64)
