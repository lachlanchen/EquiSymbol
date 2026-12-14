"""Check action accounting, printed teacher targets and device-independent selection."""

import numpy as np
import pytest
import torch
from research import stream_whole_lesson as train, train_stream_whole_ink as fit
from research import schedule_stream_visible as schedule


def fixture():
    torch.manual_seed(718)
    inputs = torch.randint(256, (2, 16, 384)).float() / 255
    masks = torch.tensor([[1] + [0] * 12 + [2, 16, 16]] * 2)
    events = torch.tensor([[0, 1, 0, 2, 5], [3, 1, 4, 0, 2]])
    first = torch.tensor([[0, 3, 0, 0, 0], [0, 7, 0, 0, 0]])
    last = torch.tensor([[0, 6, 0, 0, 0], [0, 8, 0, 0, 0]])
    alphabet = torch.randint(256, (412, 256), dtype=torch.uint8)
    ids = torch.tensor([[66, 0, 0x20001, 0, 0], [0, 0, 0, 67, 0]])
    table = torch.full((0x110000,), -1, dtype=torch.int32)
    table[66] = table[67] = 318
    table[0x20001] = 322
    assert torch.equal(
        train.expected(table, train.old.pre.law(ids), events == 0)[events == 0],
        torch.tensor([318, 322, 318]),
    )
    marks = alphabet[table[ids].long()]
    history = train.pen.display((inputs[:, :, 128:] * 255).byte(), marks, events, first, last).shift()
    batch = train.old.Input(
        inputs, masks, history, events, marks.float() / 255, train.old.pre.law(ids), first, last
    )
    return train.ink.Writer(alphabet), table, batch


def plan():
    x = np.zeros(1, dtype=schedule.ROW)
    x["n"] = 2
    x["active"] = 9
    x["outputs"] = 13
    return schedule.Schedule(np.array([0, 1], dtype="<u4"), x)


@pytest.mark.parametrize("mixed", [True, False])
def test_gates_and_drawings(mixed):
    model, table, b = fixture()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed):
        loss, stats = train.objective(model, table, b, training=True)
    loss.backward()
    assert loss.isfinite() and all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )
    info = train.summary(stats, plan(), training=False)
    assert info["excluded"] == 0 and info["observations"]["labels"] == 3
    assert info["observations"]["glyphs"] == 9 and info["covered_draw_nats"] > 0
    assert all(x.grad.abs().max() > 0 for x in model.palette.parameters())


def test_unknown_label_dev_is_missing_and_fit_raises():
    model, table, b = fixture()
    table[0x20001] = -1
    with pytest.raises(RuntimeError, match="Missing"):
        train.objective(model, table, b, training=True)
    loss, stats = train.objective(model, table, b, training=False)
    assert train.summary(stats, plan(), training=False)["excluded"] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        train.summary(
            torch.cat([loss[None].detach(), stats, loss[None].detach()]), plan(), training=True
        )


def test_projection_matches_only_feasible_layers():
    rows = [plan()] * 5
    trial = {"trace": [{}, {}] + [dict(mean=4000)] * 5}
    chosen, info = fit.choose(rows, trial, 5)
    assert len(chosen.batch) == 3 and not info["matched"] and info["seconds"] == 12000
    matched, info = fit.choose(rows, trial, 2)
    assert len(matched.batch) == 2 and info["matched"]
    trial["trace"][2]["mean"] = 18000
    with pytest.raises(ValueError, match="No complete"):
        fit.choose(rows, trial, 5)


def test_previous_weights_cannot_change_the_physical_table():
    model, _, _ = fixture()
    assert "pictures" not in model.state_dict()
    s = model.sizes()
    assert s["total"] == 544774 and s["palette"] == 50688 and "readout" not in s
    assert train.sources()
