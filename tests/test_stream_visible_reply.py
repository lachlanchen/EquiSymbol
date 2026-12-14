import pytest
import torch

from radial import stream_visible_reply as m


def tiny():
    torch.manual_seed(211)
    return m.Writer(
        m.Configuration(
            m.Page(depth=2, channels=16, heads=2, hidden=64, restore=32),
            depth=3,
            width=48,
            hidden=128,
            heads=3,
            pointer=32,
            groups=12,
            distance=3,
        )
    )


def examples():
    roles = torch.tensor([[1, 2, 0, 0, 0, 0, 4, 16], [0, 0, 0, 1, 0, 0, 0, 4]])
    observations = torch.randn(2, 8, 384)
    action = torch.tensor([[0, 1, 3, 0, 2, 5], [1, 1, 1, 0, 0, 2]])
    starts = torch.tensor([[0, 2, 0, 0, 0, 0], [1, 4, 0, 0, 0, 0]])
    ends = torch.tensor([[0, 4, 0, 0, 0, 0], [2, 4, 2, 0, 0, 0]])

    def byte(n):
        return torch.randint(0, 256, (2, n, 256), dtype=torch.uint8)

    return observations, roles, byte(8), byte(6), action, starts, ends


def test_exact_visible_feedback():
    x, f, raw, y, g, a, b = examples()
    canvas = m.display(raw, y, g, a, b)
    assert canvas.width.tolist() == [[1, 3, 0, 1, 0, 0], [2, 1, 3, 1, 1, 0]]
    assert canvas.event.tolist() == [[0, 0, 3, 0, 2, 5], [0, 0, 0, 0, 0, 2]]
    for z in range(2):
        for k in range(6):
            marks = canvas.ink[z, k]
            if g[z, k] == 1:
                stamps = raw[z, a[z, k] : b[z, k] + 1].float()
                expect = torch.stack((stamps[0], stamps.mean(0), stamps[-1])) / 255.0
                assert torch.equal(marks, expect)
            elif g[z, k] == 0:
                assert torch.equal(marks, y[z, k].float().expand(3, -1) / 255)
            else:
                assert not marks.any()
    assert canvas.shift().event.tolist() == [[1, 0, 0, 3, 0, 2], [1, 0, 0, 0, 0, 0]]
    with pytest.raises(ValueError):
        m.display(raw, y.float(), g, a, b)


def test_identical_lift_and_brush():
    x, f, raw, y, g, a, b = examples()
    # A drawn image exactly reproduces a one-picture lift.
    q = m.display(raw, y, g, a, b)
    y[1, 1] = raw[1, 4]
    g[1, 1] = m.DRAW
    for old, new in zip(q, m.display(raw, y, g, a, b), strict=True):
        assert torch.equal(old, new)


def test_whole_groups_and_no_crossing():
    net = tiny().eval()
    x, f, raw, y, g, a, b = examples()
    memory = net.encode(x, f)
    assert memory.last.tolist() == [[-1, 0, 5, 5, 5, 5, 5, 6], [2, 2, 2, 2, 6, 6, 6, 6]]
    state = torch.randn((2, 6, 48))
    start = net.starts(memory, state)
    last = net.stops(memory, state, a)
    for z in range(2):
        for k in range(6):
            assert torch.equal(start[z, k] != m.MASK, f[z] == 0)
            for j in range(8):
                ok = a[z, k] <= j and bool((f[z, a[z, k] : j + 1] == 0).all())
                assert (last[z, k, j] != m.MASK) == ok
    f.fill_(2)
    sealed = net.encode(x, f)
    assert (net.verbs(sealed, state)[:, :, 1] == m.MASK).all()


def test_parallel_and_cached_no_future():
    net = tiny().eval()
    x, f, raw, y, g, a, b = examples()
    memory = net.encode(x, f)
    timeline = m.display(raw, y, g, a, b).shift()
    h, _ = net.decode(memory, timeline)
    cache = None
    for k in range(6):
        z, cache = net.decode(memory, timeline.at(k), past=cache, cache=True)
        torch.testing.assert_close(h[:, k : k + 1], z, atol=5e-6, rtol=4e-5)
    with pytest.raises(ValueError):
        net.decode(memory, timeline, past=cache, cache=True)
    original = net(x, f, timeline, a)
    y[:, 3:] = 0
    # Change the current target and every later one.
    g[:, 3:] = m.HALT
    b[:, 3:] = 4
    a[:, 3:] = 4
    other = net(x, f, m.display(raw, y, g, a, b).shift(), a)
    for i, (u, v) in enumerate(zip(original, other, strict=True)):
        last = 3 if i == 3 else 4
        assert torch.equal(u[:, :last], v[:, :last])
    assert not torch.equal(original[0][:, 4], other[0][:, 4])
    assert torch.equal(original[1] * 255, (original[1] * 255).round())


def test_zero_padded_observation_and_append():
    net = tiny().eval()
    x, f, raw, y, g, a, b = examples()
    state = m.display(raw, y, g, a, b).shift()
    old = net(x, f, state, a)
    x[f != 0] = 500
    now = net(x, f, state, a)
    for before, r in zip(old, now, strict=True):
        assert torch.equal(before, r)
    # Padding to a second multiple of four changes no valid outputs.
    z = net(
        torch.nn.functional.pad(x, (0, 0, 0, 4)), torch.nn.functional.pad(f, (0, 4), value=16), state, a
    )
    for i, (before, r) in enumerate(zip(old, z, strict=True)):
        if i >= 2:
            r = r[:, :, :8]
        torch.testing.assert_close(before, r, atol=1e-5, rtol=1e-4)
    with pytest.raises((IndexError, RuntimeError)):
        net.encode(x, torch.full_like(f, 0x4E01))
