from hashlib import sha256
import torch
import pytest
from radial.ilm.views import Pair, correspondence
from radial.ilm.learn import Learner, model, loss
from radial.ilm.language import Input, Model
from radial.ilm.context import Context
from radial.ilm.prediction import blocks, losses


@pytest.fixture
def learn():
    torch.set_num_threads(1)
    return Learner(model("scratch", seed=812))


def unequal():
    return Pair.read(
        dict(
            id="p",
            question="x",
            source="ABC",
            other={"source": "Xyza", "question": "more"},
            ends=[[2, 1], [3, 4]],
            spans=[[1, 2], [0, 1]],
        ),
        layer=Input("trained"),
    )


def test_linked_unequal_groups_and_spans(learn):
    item = unequal()
    batch = learn.prepare([item])
    g = batch.groups
    assert g.lengths.tolist() == [2, 1, 1, 3]
    assert g.opposite.tolist() == [2, 3, 0, 1]
    assert batch.locations.tolist() == [[192, 96]]
    x = torch.arange(16, dtype=torch.float32).reshape(2, 8, 1).requires_grad_()
    z = g.mean(x)
    assert z[:, 0].tolist() == [1.5, 3.0, 12.0, 14.0]
    z.sum().backward()
    torch.testing.assert_close(
        x.grad.flatten(), torch.tensor([0, 0.5, 0.5, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1 / 3, 1 / 3, 1 / 3])
    )
    for _ in range(15):
        hide, which = g.mask((2, 8), block=1)
        assert torch.equal(which, g.owners.new_tensor(which.tolist(), dtype=torch.bool)[g.opposite])
        a, b = which[:2].int().tolist()
        assert hide.int().tolist() == [[0, a, a, b, 0, 0, 0, 0], [0, 0, 0, 0, a, b, b, b]]
    stats = learn.step(batch)
    assert stats["answers"] == 1 and stats["hidden"] == 4 and stats["reader_grad"] > 0


def test_no_supervised_targets_required(learn, tmp_path):
    free = Pair.read({"id": "u", "source": "树木甲骨文"})
    batch = learn.prepare([free])
    with pytest.raises(ValueError):
        learn.step(batch, coefficient=0.0)
    with pytest.raises(ValueError):
        learn.step(batch, kind="detached")
    result = learn.step(batch)
    assert result["answers"] == 0 and result["prediction"] > 0 and result["head_grad"] > 0
    assert learn.net.reader.length.grad is None
    f = tmp_path / "saved"
    for keep in (False, True):
        raw = learn.export(prediction=keep)
        f.write_bytes(raw)
        pin = sha256(raw).hexdigest()
        a = Model.load(f, pin).read("Q", "木")
        if keep:
            b = Context.load(f, pin)
            assert a == b.reader().read("Q", "木")
            assert b.predict("x", "y", [0]).values.shape == (1, 64)


def test_matches_registered_effect_loss(learn):
    examples = [
        Pair.read(dict(id=str(i), question="ab", source="cdefg" * i, other={"source": "hijab" * i}))
        for i in (1, 3)
    ]
    batch = learn.prepare(examples)
    with torch.no_grad():
        learn.net.eval()
        r = torch.Generator().manual_seed(912)
        x = blocks(batch.page.sizes, batch.page[0].shape[1], True, generator=r)
        view = learn.net(batch.page, batch.bank, x, True, "effect")
        old, _ = losses(view)
        z, _ = loss(learn.net, batch, rng=torch.Generator().manual_seed(912))
        torch.testing.assert_close(z, 2 * old)


@pytest.mark.parametrize(
    "data",
    [
        dict(spans=[]),
        dict(spans=[[0, 2], [0, 2]]),
        dict(spans=[[0, 9]]),
        dict(spans=[[False, 2]]),
        dict(other={"source": "a"}),
        dict(ends=[[1, 2]]),
        dict(answers=["a"]),
    ],
)
def test_malformed(data):
    with pytest.raises(ValueError):
        Pair.read(dict(id="bad", question="q", source="doc", **data))


@pytest.mark.parametrize(
    "ends", [[[3, 1]], [[2, 1], [3, 1], [4, 2]], [[0, 0], [4, 2]], [[4, True]], [], [(1, 2, 3)]]
)
def test_malformed_coordinates(ends):
    with pytest.raises(ValueError):
        correspondence(4, 2, ends)
