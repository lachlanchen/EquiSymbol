"""A visible result is a new operand, including its precision and mistakes."""

from fractions import Fraction
import pytest
import torch
from radial.stream_folio import Glyph, Folio
from equisymbol import amount_eye as eye, amount_calculation as m
from research.rolling_report.train import calibrate


def test_surface():
    assert m.number(" ($1,003.05) ") == Fraction(-100305, 100)
    assert m.number("9.35%.") == Fraction(935, 10000)
    assert m.number("$-3.55") == Fraction(-355, 100)
    assert m.number("1,23") is None and m.number("3/4 and 1") is None
    assert (
        m.number("2020: 34")
        == m.number("2.4m")
        == m.number("1e123")
        == m.number("ny")
        is None
    )
    assert m.fixed(Fraction(1, 200000)) == "0"
    assert m.fixed(Fraction(-3, 200000)) == "-0.00002"
    assert m.fixed(Fraction(-5, 200000)) == "-0.00002"
    assert m.good("Yes.", "yes") and m.good("10%", 0.1)
    assert not m.good("10", 0.1) and not m.good("20 / 2", 10)
    assert m.good("0.10001", 0.1) and not m.good("0.1000101", 0.1)


def test_addresses():
    def do(pair, s):
        return m.execute(m.ACTIONS.index(pair), s)

    k = (-2, -1, "reverse_change")
    assert do(k, ["yes", "2", "3"]) == dict(
        index=m.ACTIONS.index(k),
        operation="change",
        turns=[3, 2],
        operands=["3", "2"],
        result="0.5",
    )
    for row in (["0", "2"], ["2"], ["1", "yes", "2"], ["3", None]):
        assert do(k, row) is None
    assert m.positives(["2", "2"], "4") == [
        m.ACTIONS.index((-2, -1, x)) for x in ("add", "multiply")
    ]
    assert m.positives(["3", "4"], "18") == [0]
    assert do((-2, -1, "multiply"), ["1000000000000000", "1000000000000000"]) is None


def test_order_before_admission():
    scores = torch.zeros(len(m.ACTIONS))
    scores[m.ACTIONS.index((-4, -3, "add"))] = 0.8
    scores[m.ACTIONS.index((-2, -1, "add"))] = 0.2
    assert eye.select(scores, ["1", "2"], 0.75)["decision"] == "unavailable"
    assert eye.select(scores, ["1", "2", "3", "4"], 0.85)["decision"] == "threshold"
    assert eye.select(scores, ["1", "2", "3", "4"], 0.8)["program"]["result"] == "3"


def test_calibration_and_mass():
    p = torch.zeros((68, len(m.ACTIONS)))
    j = m.ACTIONS.index((-2, -1, "add"))
    p[:, j] = 0.7
    p[:, 0] = 0.3
    info = [(["1", "3"], 4, [j])] * 64 + [(["1", "3"], 9, [0])] * 4
    assert not calibrate(p, info)["qualified"]
    assert calibrate(p[:64], info[:64])["threshold"] == 0.5
    assert not calibrate(p[:63], info[:63])["qualified"]
    z = torch.tensor([[0.2, 0.3, 0.5]], requires_grad=True)
    loss = eye.loss(z.log(), torch.tensor([[False, True, True]]))
    loss.backward()
    assert loss.item() == pytest.approx(-torch.log(torch.tensor(0.8)).item())
    assert torch.allclose(z.grad, torch.tensor([[1.0, -0.25, -0.25]]))


def page(color, text):
    return Folio((Glyph(4, 4, bytes([color] * 3 + [255]) * 16, text=text),))


def test_pixels_history_and_labels():
    torch.manual_seed(61)
    net = eye.Reader().eval()
    bank = eye.Pages()
    rows = [
        bank.append(page(k, t)) for k, t in [(0, "1"), (255, "1"), (0, "2"), (111, "e")]
    ]
    assert bank.rows[1] == bank.rows[3] and len(bank.ids) == 3
    for i in rows[:3]:
        bank.window([i, 4, 4])
    args = bank.build()
    y = net(*args, current=True)
    assert torch.allclose(y[0], y[1], atol=1e-6, rtol=0) and torch.allclose(
        y[0], y[2], atol=1e-6, rtol=0
    )
    px, grid, pos = args
    # Replacing every earlier question at the same batch address must be bit exact.
    changed = pos.clone()
    changed[:, -3] = rows[1]
    assert torch.equal(y, net(px, grid, changed, current=True))
    z = net(*args, current=False)
    assert torch.allclose(z[0], z[2], atol=1e-6, rtol=0) and not torch.allclose(
        z[0], z[1], atol=1e-6
    )
    assert (
        eye.Eye(net, "current", 0.8).read([page(0, "1")], [])["decision"] == "too_early"
    )


def test_no_future_padding():
    bank = eye.Pages()
    r = bank.append(page(255, "s"))
    bank.window([r] * 5)
    net = eye.Reader().eval()
    x = net(*bank.build())
    bank.append(Folio(page(0, "c").cells * 33))
    assert torch.allclose(x, net(*bank.build()), atol=1e-6)
