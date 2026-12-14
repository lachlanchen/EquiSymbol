from types import SimpleNamespace
from test_stream_cursive_desk import cases
import pytest
import torch

from research.time_stream_cursive import execute, ARMS, rounds, raw, group


@pytest.mark.parametrize("verb", (0, 1, 2))
def test_print_lift_stop(verb):
    pen = raw.pen
    net = pen.Cursive("tied").requires_grad_(False).eval()
    net.choose.weight.zero_()
    net.choose.bias.fill_(-30.0)
    net.choose.bias[verb] = 30.0
    caller = pen.Writer(net)
    q = SimpleNamespace(page=cases()[0][1], limit=3)
    ref = caller.write(q.page, maximum=q.limit)
    r = execute(q, (caller, caller), torch.device("cpu"), ref)
    assert r["first_event"] and r["first_ink"] and r["compare"]["exact"]
    assert r["actions"] == (1 if verb == 2 else 3)
    assert r["cells"] == r["original"] + r["painted"]
    assert r["painted"] == (3 if verb == 0 else 0)
    assert bool(r["original"]) == (verb == 1)
    assert bool(r["serialized"]) == (verb != 2)
    assert 0 < r["ink_ns"] < r["total_ns"] == r["ink_ns"] + r["read_ns"]
    log = [
        dict(index=n, sweep=i, arm=ARMS[a], **r)
        for i, seq in enumerate(rounds())
        for a in seq
        for n in range(34)
    ]
    out = group(log)
    for part in out.values():
        assert all(x == 1 for x in part["times_large"].values())
        assert part["prior"]["exact"] == 34
        assert part["identical_repeats"] == 5
    log[-1]["input"] = "wrong question"
    with pytest.raises(AssertionError):
        group(log)
