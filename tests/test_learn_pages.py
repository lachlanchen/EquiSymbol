import math
from dataclasses import replace

import pytest
import torch

from equisymbol import learn_pages as lp


def test_geometry():
    torch.manual_seed(723)
    a = torch.randn(8, 2, 32, dtype=torch.float64)
    b = torch.randn_like(a)
    ra = lp.rotate.plane(a)
    rb = lp.rotate.plane(b)
    direct = ((ra[0] @ ra[1] - rb[0] @ rb[1]) ** 2).sum((-2, -1))
    assert torch.allclose(direct, lp.distance2(a, b), rtol=2e-13, atol=1e-12)
    # Common inputs, the actual perturbation obeys the uniform bound.
    v = torch.randn((8, 17, 32), dtype=torch.float64)
    movement = v @ (ra[0] @ ra[1] - rb[0] @ rb[1])
    assert (movement.square().sum(-1) <= direct[:, None] * v.square().sum(-1)).all()
    assert lp.distance2(a, a).max().item() < 1e-12


def test_legal_actions():
    logits = torch.zeros(2, lp.surface.SIZE)
    logits[0, lp.surface.STOPS[0] + 1] = 1000
    logits.requires_grad_(True)
    out = lp.paint_loss(logits, (51, lp.surface.STOPS[-1]))
    out.backward()
    assert logits.grad[0, lp.surface.STOPS[0] + 1].item() == 0
    assert logits.grad[0, 51] < 0
    n = lp.surface.CONTENT + len(lp.surface.STOPS)
    assert out.item() == pytest.approx(math.log(n) - math.log(2) / 2, abs=2e-6)
    assert all(logits.grad[-1, k] < 0 for k in lp.surface.STOPS)
    with pytest.raises(ValueError):
        lp.paint_loss(logits, (5, 41))


def lesson(tmp, rows):
    f = tmp / "train.jsonl"
    f.write_bytes(b"".join(map(lp.encoded, rows)))
    return lp.inspect(f)


def test_manifest(tmp_path):
    a = tmp_path / "q"
    a.write_bytes(b"ink")
    f, keys = lesson(
        tmp_path, [dict(question_file="q", page="Another", answer="Hello")]
    )
    assert list(lp.read_rows(f, keys))[0]["question"] == b"ink"
    a.write_bytes(b"paper")
    with pytest.raises(ValueError):
        list(lp.read_rows(f, keys))
    for bad in [
        dict(question_file="missing", answer="1"),
        dict(question="7", page="abcd", answer_file="../x"),
        dict(question="?"),
        dict(question="Hi", question_file="q", answer="No"),
        dict(question="Hi", answer="A", mode="anything"),
    ]:
        with pytest.raises(ValueError):
            lesson(tmp_path, [bad])
    with pytest.raises(ValueError):
        lp.parse(b'{"question":"Hi","answer":"a","answer":"b"}', tmp_path)
    with pytest.raises(ValueError):
        lp.parse(b'{"answer_file":"/etc/passwd","question":"?"}', tmp_path)


def test_anchor():
    s = lp.State.initial()
    v = s.vectors.clone()
    v[1, 1, 5] += 2
    v[3, 1, 2] -= 4
    saved = v.clone()
    summary = lp.constrain(v, s.vectors)
    assert summary["constrained"] == 2 and summary["distance"] <= lp.RADIUS
    assert torch.equal(saved[0], v[0])
    assert not torch.equal(v, saved)
    with pytest.raises(ValueError):
        replace(s, vectors=saved).check()
    v[0, 0].zero_()
    with pytest.raises(ValueError):
        lp.constrain(v, s.vectors)


def step(up):
    up.op.zero_grad(set_to_none=True)
    z = up.z
    loss = (z.sin() * 2 + z.square()).sum()
    loss.backward()
    return up.finish(["1" * 64])


def test_resume(tmp_path):
    update = lp.Update(lp.State.initial(), "cpu")
    for _ in range(5):
        step(update)
    snapshot = update.snapshot()
    folder = tmp_path / "state"
    receipt = lp.write(folder, snapshot, {})
    restart = lp.restore(folder, lp.brief(receipt)["receipt"])[0]
    assert restart.identity == snapshot.identity
    with pytest.raises(FileExistsError):
        lp.write(folder, snapshot, {})
    with pytest.raises(ValueError):
        lp.restore(folder, "2" * 64)
    other = lp.Update(restart, "cpu")
    for _ in range(3):
        assert step(other) == step(update)
    assert update.snapshot().identity == other.snapshot().identity
    # Deployment after removing the optimizer is independent of that state.
    (folder / "adam.safetensors").unlink()
    deployed, meta = lp.restore(folder, training=False)
    assert torch.equal(deployed, snapshot.vectors)
    assert meta == receipt
    (folder / "weights.safetensors").write_bytes(b"other")
    with pytest.raises(ValueError):
        lp.restore(folder, training=False)


def test_corrections():
    for text in ["This is an answer.", "視覺學習", "a×2."]:
        stream = lp.language.see(text).files["glyphs.eqg"]
        assert lp.answer_codes(stream) == lp.answer_codes(text)
    with pytest.raises(ValueError):
        lp.answer_codes(" ")
    with pytest.raises(ValueError):
        lp.answer_codes(" blue" * 500)
