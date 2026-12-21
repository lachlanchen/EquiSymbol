from pathlib import Path

import torch
import pytest

from equisymbol.visual_dialogue import lesson_state as s


def model():
    torch.manual_seed(73)
    m = torch.nn.Sequential(
        torch.nn.Linear(3, 5), torch.nn.GELU(), torch.nn.Linear(5, 1)
    )
    return m, torch.optim.AdamW(m.parameters(), lr=0.03, betas=(0.9, 0.95), fused=False)


CONFIG = {"revision": "local-test", "sources": "one", "steps": 2}


def fit(m, op, i):
    op.zero_grad(set_to_none=True)
    x = torch.tensor([[i, 2, 1], [3, -4, 2]], dtype=torch.float32)
    loss = (m(x) - (i + 1)).square().mean()
    loss.backward()
    op.step()
    return {"step": i, "loss": loss.item()}


def test_identical_next_update_and_release(tmp_path):
    base = tmp_path / "model"
    a, op = model()
    log = [fit(a, op, 1)]
    with s.writing(base, resume=False) as root:
        one = s.snapshot(root, CONFIG, a, op, log)
        with pytest.raises(ValueError, match="terminal"):
            s.finish(root, CONFIG, a, log)
        with pytest.raises(RuntimeError, match="in progress"):
            with s.writing(base, resume=True):
                pass
    with pytest.raises(FileExistsError):
        with s.writing(base, resume=False):
            pass
    log.append(fit(a, op, 2))
    b, next_op = model()
    with s.writing(base, resume=True) as root:
        old, sha = s.resume(root, CONFIG, b, next_op)
        assert old == log[:1] and sha == one
        old.append(fit(b, next_op, 2))
        assert old == log
        sa, sb = s.training_state(a, op, 2), s.training_state(b, next_op, 2)
        assert sa.keys() == sb.keys() and all(
            torch.equal(v, sb[k]) for k, v in sa.items()
        )
        two = s.snapshot(root, CONFIG, b, next_op, old)
        assert [f.name for f in root.glob("state-*.safetensors")] == [
            f"state-{two}.safetensors"
        ]
        with pytest.raises(ValueError, match="obsolete"):
            s.snapshot(root, CONFIG, b, next_op, old)
        card = s.finish(root, CONFIG, b, old)
    assert card["weights"] == s.hashfile(base / "reader.safetensors")
    c, _ = model()
    assert s.restore(base, c, "local-test") == card
    assert all(torch.equal(u, v) for u, v in zip(a.parameters(), c.parameters()))
    with pytest.raises(ValueError, match="Different"):
        s.restore(base, c, "other")
    with pytest.raises(FileExistsError, match="complete"):
        with s.writing(base, resume=True):
            pass
    wrong = torch.nn.Linear(5, 1)
    with pytest.raises(ValueError):
        s.restore(base, wrong, "local-test")


def test_tamper(tmp_path):
    base = tmp_path / "model"
    a, op = model()
    with s.writing(base, resume=False) as root:
        log = [fit(a, op, 1)]
        pin = s.snapshot(root, CONFIG, a, op, log)
        f = Path(root / s.LATEST)
        metadata = s.read_json(f)
        b, o = model()
        orig = s.weights(b)
        with pytest.raises(ValueError, match="settings changed"):
            s.resume(root, CONFIG | {"sources": "two"}, b, o)
        s.write_json(f, {**metadata, "completed": 2})
        with pytest.raises(ValueError, match="settings changed"):
            s.resume(root, CONFIG, b, o)
        s.write_json(f, metadata)
        (root / f"state-{pin}.safetensors").write_bytes(b"incomplete")
        with pytest.raises(ValueError, match="changed update"):
            s.resume(root, CONFIG, b, o)
        assert not o.state and all(
            torch.equal(v, orig[k]) for k, v in b.named_parameters()
        )


def test_missing_and_nonfinite(tmp_path):
    with pytest.raises(ValueError, match="completed checkpoint"):
        with s.writing(tmp_path, resume=True):
            pass
    with pytest.raises(ValueError, match="Non-finite"):
        s.save(tmp_path, {"x": torch.tensor(float("inf"))}, final=False)
    assert not list(tmp_path.glob("*.safetensors"))
