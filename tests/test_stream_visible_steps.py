import pytest
import torch
from test_stream_visible_reply import tiny, examples
from radial import stream_visible_reply as m
from radial import stream_visible_steps as a


def test_strict_and_alias_ties():
    # If equal starts with deterministic ends are tied, check *both*.
    cells = torch.tensor([[True, False, True]])
    r = m.chains((~cells).long())
    k = torch.zeros(1, 3)

    def end(ids):
        return torch.zeros((1, ids.shape[1], 3))

    p = a.choose(k, end, cells, r, block=1)
    assert (p.first.item(), p.last.item(), p.inspected.item(), p.ties.item()) == (0, 0, 2, 2)
    k[0, 2] = 1
    p = a.choose(k, end, cells, r, block=1)
    assert p.first.item() == 2 and p.ties.item() == 1 and p.inspected.item() == 1
    assert p.log_probability > p.frontier
    cells.fill_(True)
    # The strongest prior loses to the lower-ranked concentrated alternative.
    k = torch.tensor([[0.6, 0.0001, 0.3999]]).log()
    p = a.choose(k, end, cells, m.chains((~cells).long()), block=1)
    assert p.first.item() == 2
    with pytest.raises(ValueError):
        a.choose(k, end, cells & False, r)
    bad = k.clone()
    bad[:, 0] = float("nan")
    with pytest.raises(ArithmeticError):
        a.choose(bad, end, cells, m.chains((~cells).long()))


def test_shortcuts_against_independent_exhaustion():
    torch.manual_seed(39244)
    comparisons = 0
    reduced = 0
    for s in (1, 2, 3, 5, 16, 31, 64, 91):
        for scale in (0.0, 0.1, 2.0, 100):
            k = torch.randn(11, s) * scale
            q = torch.randn(11, s, s) * scale
            ok = torch.rand(11, s) > 0.19
            ok[:, 0] = True
            limits = m.chains((~ok).long())

            def stop(ids):
                return q.gather(1, ids[..., None].expand(-1, -1, s))

            choice = a.choose(k, stop, ok, limits, block=1)
            complete = a.choose(k, stop, ok, limits, block=1, full=True)
            for i in (0, 1, 2, 5):
                assert torch.equal(choice[i], complete[i])
            reduced += int((choice.inspected < complete.inspected).sum())
            for j in range(11):
                scores = []
                rows = k[j].double().masked_fill(~ok[j], -torch.inf).log_softmax(0)
                for u in range(s):
                    if not ok[j, u]:
                        continue
                    v = u
                    while v < s and ok[j, v]:
                        v += 1
                    cond = q[j, u, u:v].double().log_softmax(0)
                    scores.extend((float(rows[u] + e), u, u + t) for t, e in enumerate(cond))
                expected = max(x[0] for x in scores)
                pair = min((u, v) for x, u, v in scores if x == expected)
                assert pair == (choice.first[j].item(), choice.last[j].item())
                assert choice.log_probability[j].item() == pytest.approx(expected, abs=5.0e-15)
                comparisons += 1
    assert comparisons == 352 and reduced > 60


def test_full_prefix_and_cache():
    writer = tiny().eval()
    pixels, roles, stamps, *_ = examples()
    pixels[..., 128:] = stamps.float() / 255
    with torch.no_grad():
        writer.choose.weight.zero_()
        writer.choose.bias.zero_()
        writer.choose.bias[m.DRAW] = 9
    turns = a.predict(writer, pixels, roles, maximum=8)
    other = a.predict(writer, pixels, roles, maximum=8, cache=False)
    assert all(t.stop == "limit" and t.size == 8 for t in turns)
    assert all(
        i.ink == j.ink for turn, alt in zip(turns, other) for i, j in zip(turn.events, alt.events)
    )
    cut = a.predict(writer, pixels, roles, maximum=4, width=1)
    assert all(t.stop == "width" and t.size == 1 for t in cut)
    raw = torch.tensor([list(t.events[0].ink) for t in turns], dtype=torch.uint8)
    zeros = torch.zeros((2, 1), dtype=torch.long)
    first = m.display(stamps, raw[:, None], zeros, zeros, zeros)
    ask = a.predict(writer, pixels, roles, maximum=7, prefix=first)
    for k, t in enumerate(ask):
        assert [p.ink for p in t.events] == [p.ink for p in turns[k].events[1:]]
    changed = m.display(stamps, 255 - raw[:, None], zeros, zeros, zeros)
    repeat = a.predict(writer, pixels, roles, maximum=1, prefix=changed)
    assert any(q.events[0].ink != t.events[0].ink for q, t in zip(repeat, ask))
    with pytest.raises(ValueError):
        a.predict(writer, pixels, roles, maximum=12, prefix=changed)
    with pytest.raises(ValueError):
        a.predict(writer, pixels, roles, maximum=True)


def test_lift_and_stop():
    writer = tiny().eval()
    values, roles, stamps, *_ = examples()
    values[..., 128:] = stamps.float() / 255
    with torch.no_grad():
        writer.choose.weight.zero_()
        writer.choose.bias.zero_()
        writer.choose.bias[m.LIFT] = 9
        writer.choose.bias[m.HALT] = 4
    roles[1, :] = 3
    turns = a.predict(writer, values, roles, maximum=5)
    assert turns[1].stop == "eos" and len(turns[1].events) == 1 and turns[1].size == 0
    assert turns[0].stop == "limit" and len(turns[0].events) == 5
    for item in turns[0].events:
        assert roles[0, item.begin : item.end + 1].eq(0).all()
    with torch.no_grad():
        writer.choose.bias[m.HALT] = 13
    assert [q.stop for q in a.predict(writer, values, roles, maximum=1)] == ["eos", "eos"]
