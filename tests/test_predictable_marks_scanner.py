import pytest
import torch
from PIL import Image
from radial.stream_folio import png
from equisymbol.visual_dialogue import sampled_reading as s
from equisymbol.visual_dialogue import prompt, mixed, flow
from equisymbol.visual_dialogue import residual_grid as g

pytest_plugins = ["test_visual_dialogue_session"]


def packet():
    a = png(Image.new("RGB", (394, 217), "red"))
    b = png(Image.new("RGB", (310, 352), "blue"))
    return mixed.splice("Compare ", a, " and ", b, ". Which is blue?")


def test_layout():
    a = prompt.Plane(None, (1, 4, 4))
    b = prompt.Plane(None, (1, 2, 6))
    i = prompt.IMAGE_ID
    source = [22, 3, i, i, i, i, 16, 20, i, i, i, 58]
    keep, pixels = s.layout(
        source, [a, b], [torch.tensor([0, 2]), torch.tensor([0, 2])], "cpu"
    )
    assert keep.tolist() == [0, 1, 2, 4, 6, 7, 8, 10, 11]
    assert pixels.tolist() == [0, 2, 4, 6]
    source[3], source[6] = source[6], source[3]
    with pytest.raises(ValueError):
        s.layout(source, [a, b], [torch.tensor([0, 2]), torch.tensor([0, 2])], "cpu")


def test_full_reconstruction_and_continuation(caller):
    owner = flow.Reader(caller)
    q = packet()
    test = []
    with owner.stream() as line:
        full, v = mixed.write(
            line, q, limit=4, inspect=lambda i, z: test.append(z.clone())
        )
    for packed in (False, True):
        seen = []
        current = s.read(
            owner,
            q,
            "full",
            limit=4,
            reconstruct=packed,
            observe=lambda i, z: seen.append(z.clone()),
        )
        assert len(seen) == len(test) > 0 and all(
            torch.equal(a, b) for a, b in zip(test, seen, strict=True)
        )
        assert current.output.record() == full.answer.record()
        assert v["positions"] == current.receipt()["model_positions"]
    info = s.read(owner, q, "small", limit=3).receipt()
    assert tuple(map(g.size, current_grid(current))) == info["original"]
    assert info["encoded"] == tuple(g.smaller(*x) for x in info["original"])
    assert 0 < info["kept"] < current.receipt()["kept"]
    with pytest.raises(ValueError):
        s.read(owner, q, "predict")
    assert not owner._running
    assert s.read(owner, q, "grid", limit=3).receipt()["kept"] > 0


def current_grid(sample):
    return [p.grid for p in sample.plan.target.planes]


@torch.inference_mode()
def test_spatial_rotations_are_kept(caller):
    q = packet()
    plan, _ = s.prepare(caller.proc, q, "grid")
    trunk = caller.trunk
    step = s.session.input_step(trunk, plan.target)
    args, picks = s.compact(trunk, plan.target, step, "grid", None)
    dest, _ = s.layout(plan.target.ids, plan.target.planes, picks, trunk.device)
    original = step["position_ids"][1:].index_select(2, dest)
    assert torch.equal(args["position_ids"][1:], original)
    assert torch.equal(args["position_ids"][0, 0], torch.arange(len(dest)))
    assert torch.equal(original[:, :, -1], step["position_ids"][1:, :, -1])
    assert sum(map(len, picks)) == int(args["visual_pos_masks"].sum())
    assert all(
        x.size(0) == sum(map(len, picks)) for x in args["deepstack_visual_embeds"]
    )
    model = g.Predictor(args["inputs_embeds"].shape[-1], 8, 8)
    linear, x = s.compact(trunk, plan.target, step, "linear", None)
    new, y = s.compact(trunk, plan.target, step, "predict", model)
    assert torch.equal(linear["inputs_embeds"], new["inputs_embeds"])
    assert all(
        torch.equal(a, b) and len(a) == len(d)
        for a, b, d in zip(x, y, picks, strict=True)
    )
