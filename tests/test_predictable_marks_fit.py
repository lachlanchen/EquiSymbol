from safetensors import torch as st
import torch

from research.predictable_marks import fit as f
from equisymbol.visual_dialogue import residual_grid as g


def test_index_preserves_image_boundaries():
    r = [
        dict(height=7, width=8, start=0, length=56, task="charts"),
        dict(height=3, width=5, start=56, length=15, task="science"),
    ]
    rows, labels, n = f.blocks(r)
    assert n == {"charts": 40, "science": 9}
    assert int(rows[:40, :5].max()) < 56
    assert int(rows[40:, :5].min()) >= 56
    assert (labels[:40] == 0).all() and (labels[40:] == 1).all()
    x = torch.randn(71, 6).bfloat16()
    a, b, t = f.fetch(x, rows)
    for k, rec in enumerate(r):
        grid = g.stencil(rec["height"], rec["width"])
        examples = grid.examples(g.unit(x[rec["start"] :][: rec["length"]]))
        for direct, batched in zip(examples, (a, b, t), strict=True):
            assert torch.equal(direct, batched[labels == k])


def test_fit_and_single_pass_holdout(tmp_path):
    torch.manual_seed(1)
    width = 12
    net = g.Predictor(width, 5, 4)
    x = torch.randn(81, width).bfloat16()
    rows, tags, _ = f.blocks([dict(task="book", height=9, width=9, length=81, start=0)])
    before = f.validation(x, net, rows, tags)
    assert before["total"]["tie"] == 56
    result = list(f.learn(x, net, rows, passes=4, batch=20))
    assert len(result) == 12 and sum(r["examples"] for r in result) == 4 * 56
    assert result[0]["lr"] == f.LR and result[-1]["lr"] == f.LR * 0.05
    name = tmp_path / "predictor.safetensors"
    name.write_bytes(st.save(net.state_dict()))
    copy = g.Predictor(width, 5, 4)
    copy.load_state_dict(st.load_file(name))
    after = f.validation(x, copy, rows, tags)
    assert after == f.validation(x, net, rows, tags)
    assert (
        after["total"]["tie"] < 56
        and after["total"]["linear"] == before["total"]["linear"]
    )
    flat = tmp_path / "features.bf16"
    flat.write_bytes(x.view(torch.int16).numpy().tobytes())
    assert torch.equal(
        torch.from_file(str(flat), size=x.numel(), dtype=torch.int16)
        .view(torch.bfloat16)
        .view_as(x),
        x,
    )
