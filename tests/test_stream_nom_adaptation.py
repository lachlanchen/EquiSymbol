import math
from io import BytesIO
from PIL import Image
import pytest
import torch
from research import prepare_stream_nom_adaptation as prep
from research import train_stream_nom_adaptation as fit


def test_cuts_filter_and_coverage():
    image = Image.new("RGB", (20, 20), "white")
    image.paste("black", (4, 4, 8, 13))
    b = BytesIO()
    image.save(b, format="PNG")
    blob = b.getvalue()

    def stream(split):
        return [
            (
                dict(split=split, source=prep.corpus.address(blob), group="group"),
                blob,
                dict(
                    chars=[
                        dict(text=s, uncertain=bool(i), bbox_px=[1, 1, 14, 15])
                        for i, s in enumerate(["A", "𠀀", "C", "AB", None])
                    ]
                ),
            )
        ]

    x, y, addr, r = prep.examples("𠀀A", stream("train"))
    assert x.shape == (2, 48, 48) and y.tolist() == [1, 0] and x.any()
    assert r["supplementary"] == r["not_in_bank"] == r["uncertain"] == 1 and r["non_scalar"] == 2
    assert [z[:2] for z in addr[0]["matches"]] == [[0, 1], [1, 0]]
    assert addr[0]["matches"][0][2] == addr[0]["matches"][1][2]
    with pytest.raises(AssertionError):
        prep.examples("𠀀A", stream("test"))
    for rect in ((4, 1, 17, 2), (0, 1, 0, 1), (0, 0, 2, -1), (1, 2, 3.4, 4)):
        with pytest.raises(ValueError):
            prep.cut(image, rect)


def test_draws_and_transforms():
    a = fit.draws(22, 3, 5, 3)
    assert a.shape == (3, 256) and torch.equal(a, fit.draws(22, 3, 5, 3))
    assert a[:, :128].min() == 0 and a[:, :128].max() == 2
    assert a[:, 128:].min() == 3 and a[:, 128:].max() == 7
    x = torch.full((256, 48, 48), 192, dtype=torch.uint8)
    y = fit.batch(x, torch.Generator().manual_seed(10), fit.lattice("cpu"))
    assert y.shape == (256, 1, 48, 48) and torch.equal(y[:64, 0], x[:64].float() / 255)
    assert not torch.equal(y[64:, 0], x[64:].float() / 255)
    assert y.min() >= 0 and y.max() <= 1


def test_direction_loss_equals_exact_sum_and_keeps_bank():
    y = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    q = torch.tensor([[1.0, 1.0], [0.0, 2.0], [-1.0, 0.0]])
    ell, acc = fit.objective(y, q, torch.tensor([0, 1]))
    other = math.exp(40 / math.sqrt(2))
    reference = (
        math.log((other + 1 + math.exp(-40)) / other) + math.log(1 + (other + 1) * math.exp(-40))
    ) / 2
    assert abs(ell.item() - reference) < 1e-6 and acc == 1
    ell.backward()
    assert q.grad is None and y.grad is not None and torch.isfinite(y.grad).all()
    assert fit.schedule(1) < fit.schedule(400) and fit.schedule(400) == pytest.approx(0.00018)
    assert fit.schedule(8192) == pytest.approx(0.000018)
    with pytest.raises(ValueError):
        fit.schedule(8193)


def test_two_sides_of_the_threshold_are_checked():
    import base64
    from research.emit_stream_nom_adaptation import check_wire
    from radial.stream_factor_code import Factors

    d = dict(
        text="AB",
        first=[0.4, 0.8],
        margin=[0.08, 0.1],
        mask=[False, True],
        address=base64.b64encode(Factors(3).pack([1, 0])).decode(),
    )
    check_wire(d, 3, "BAC", [0.6, None], 2)
    with pytest.raises(ValueError):
        check_wire(d, 3, "BAC", [0.6, None], 3)
    with pytest.raises(ValueError):
        check_wire({**d, "mask": [True, True]}, 3, "BAC", [0.6, None], 2)
    with pytest.raises(ValueError):
        check_wire(d, 3, "ABC", [0.6, None], 2)


def test_teaching_is_different_from_availability():
    from research.grade_stream_nom_adaptation import sections

    z = ({"A", "𠀀"}, {"A"}, {"𠀀"}, {"B", "𠀀"})
    assert "high_type_only" in sections("𠀀", z)
    assert sections("B", z) == ["no_gradient", "not_drawn", "rendered"]
    assert sections("A", z) == ["optimized", "real"]


def test_bootstrap_has_equal_book_weights():
    from research.grade_stream_nom_adaptation import compare

    a = {i: dict(reference=n, edit=n // 2) for i, n in enumerate([60, 40, 100, 2000])}
    b = {i: dict(reference=k["reference"], edit=0 if i < 3 else k["reference"]) for i, k in a.items()}
    out = compare(a, b)
    assert out == dict(saved=0.25, improved=3, bounds=[-0.25, 0.50])
