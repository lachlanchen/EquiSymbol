import numpy as np
import torch
from radial.stream_picture_check import Dictionary
from radial.stream_visual_encoder import Painter, Configuration
from research import replay_stream_page_ink as replay, stream_visual_pretraining as core


def test_mixed_roles():
    roles = torch.tensor([[2, 0, 0, 1, 0, 3, 0, 1], [2, 1, 2, 1, 3, 3, 1, 2]])
    x = torch.arange(32).reshape(2, 8, 2)
    changed = replay.reverse_visible(x, roles)
    assert torch.equal(changed[0], x[0, [0, 6, 4, 3, 2, 5, 1, 7]])
    assert torch.equal(changed[1], x[1])
    assert torch.equal(replay.reverse_visible(changed, roles), x)


def test_compact():
    x = torch.tensor([0, 13, 32, 69, 21568, 0xD7FF, 0xE000, 0x104FF, 0x10FFFF])
    assert torch.equal(replay.ordinal(core.law(x)), x)
    assert replay.cjk(x.numpy()).tolist() == [False] * 4 + [True] + [False] * 4


def test_frozen_model_fixture(tmp_path, monkeypatch):
    torch.manual_seed(389)
    n = 3
    width = core.COUNT
    net = Painter(Configuration(channels=8, restore=24, hidden=64, heads=2, depth=1)).eval()
    inputs = torch.rand(n, width, 384)
    roles = torch.zeros(n, width, dtype=torch.int64)
    roles[:, : core.HIDDEN] = 2
    roles[0, 0] = 1
    roles[0, core.HIDDEN] = 3
    inputs[roles != 0] = 0
    values = torch.randint(0, 6, (n, width))
    values[0, 0] = values[0, core.HIDDEN] = core.EDGE
    valid = values < core.EDGE
    chosen = torch.arange(width)[None].expand(n, width)
    drawings = torch.rand(6, 256)
    task = core.Task(
        inputs, roles, chosen, core.law(values.clamp_max(5)), drawings[values.clamp_max(5)], valid, valid
    )
    dictionary = torch.arange(6)
    bank = Dictionary(replay.as_bytes(drawings))
    f = tmp_path / "draw.png"
    with torch.inference_mode():
        data = replay.batch(net, task, values.numpy(), (dictionary, bank), torch.device("cpu"), f)
        result = replay.certify_local(data, [f], (dictionary, bank), torch.device("cpu"), tmp_path)
    assert result["visible"]["n"] == result["hidden"]["n"] == 3
    assert np.array_equal(data["network"], data["restored"])
    assert np.array_equal(data["network"], data["swapped"])
    assert np.array_equal(data["logp"], data["restored_logp"])
    assert np.unique(data["white"]).size == 1
    monkeypatch.setattr(replay.source, "GROUPS", ("tag",))
    rec = replay.records_report(np.zeros(n), data, dictionary.numpy())
    assert rec["pooled"]["overall"]["hidden"]["n"] == n * core.HIDDEN - 1
    assert rec["pooled"]["absent_fit"]["hidden"]["n"] == 0


def test_resample():
    valid = np.ones((4, core.COUNT), dtype=bool)
    target = np.ones_like(valid, dtype=np.int32)
    rec = dict(valid=valid, target=target, network=target, erased=target * 0, backwards=target)
    got = replay.intervals(np.array([0, 0, 1, 1]), rec, draws=550)
    assert got["visible_minus_erased"]["gains"] == 4 * core.KNOWN
    assert got["hidden_minus_backwards"]["ci95"] == [0, 0]
    assert got["hidden_minus_erased"]["ci95"] == [1, 1]
