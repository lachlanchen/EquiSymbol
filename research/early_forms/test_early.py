from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from . import study, fit, seal, grade, check
from equisymbol.document_eye import earlier as e


def normalized(rng):
    x = rng.uniform(size=(3, 2, 19))
    return x / x.sum(axis=2, keepdims=True)


def test_renaming_same_features():
    rng = np.random.default_rng(44)
    raw = normalized(rng)
    perm = rng.permutation(19)
    for v in (raw, raw[:, :1]):
        x = e.features(v)
        assert x.shape == (19, 15)
        np.testing.assert_array_equal(x[perm], e.features(v[:, :, perm]))
        np.testing.assert_array_equal(x, e.features(v[:, ::-1]))
        w = rng.uniform(-1, 1, size=15)
        np.testing.assert_allclose(
            e._prob(x @ w), seal.affine(v, w), atol=1e-14, rtol=0
        )


def test_pair_signals_missing():
    zero = np.zeros((3, 2, 6))
    assert not e.features(zero).any() and not e.mix(zero).any()
    zero[1, 0, 4] = 1
    zero[2, 1, 4] = 1
    assert e.features(zero)[4, -3:].tolist() == [0, 0, 1]
    assert e.mix(zero)[4] == 1
    assert e.mix(zero[:, ::-1])[4] == 1
    zero[1, 1, 5] = -0.1
    with pytest.raises(ValueError):
        e.features(zero)


def test_regularized_fit():
    rng = np.random.default_rng(7958)
    p = [normalized(rng) for _ in range(9)]
    x = np.array([[e.features(v[:, :k]) for k in (1, 2)] for v in p])
    y = np.array([e._prob(x[i, 1, :, 4] * 4) for i in range(len(x))])
    fun = fit.objective(x, y)
    w = rng.uniform(-1, 1, size=15)
    score, g = fun(w)

    def direct(w):
        rows = [
            -y[i] @ np.log(e._prob(col @ w)) for i, pair in enumerate(x) for col in pair
        ]
        return np.mean(rows) + fit.RIDGE * np.sum(w * w)

    assert abs(score - direct(w)) < 1e-13
    for i in np.eye(15) * 1e-5:
        assert abs(g @ i - (direct(w + i) - direct(w - i)) / 2) < 1e-13
    assert fit.learn(x, y)["objective"] < fit.learn(x, y[::-1])["objective"]


def test_no_title_and_roundtrip(monkeypatch):
    image = Image.new("RGBA", (51, 64), "white")
    ImageDraw.Draw(image).line((9, 6, 25, 45, 49, 7), fill="black", width=3)
    cell = e.bank.Glyph.from_image(image, box=(6, 3, 57, 67), text="外", suggested="言")
    naked = e.symbols(e.Folio((cell,)))
    assert naked.cells[0] == cell.anonymous()
    assert e.symbols(e.png(cell.original())) == naked
    _, wire, raw = e.render(naked)
    assert e.symbols(wire) == naked and raw
    with pytest.raises(ValueError):
        e.symbols(e.Folio((cell,) * 3))
    with pytest.raises(TypeError):
        e.symbols("外")
    col = SimpleNamespace(names=("乙", "人"))
    reg = SimpleNamespace(centers=[0, 1])
    reader = e.Reader(col, None, reg, ("乙", "天"), np.zeros(15))

    def prediction(seq):
        cells = e.symbols(seq)
        return cells, None, np.ones((3, 1, 3)) / 3

    monkeypatch.setattr(reader, "observe", prediction)
    data = reader.read(wire)
    assert data == reader.read(e.png(image))
    assert data.record["suggestions"][0]["text"] == min(reader.names)
    assert e.reading.channel(
        e.reading.opaque(data.files["reading.eqg"])
    ).spelling() == min(reader.names)
    monkeypatch.setattr(reader, "observe", lambda _: (naked, None, np.zeros((3, 1, 3))))
    abstain = reader.read(wire)
    assert set(abstain.files) == {"drawings.eqg", "drawings.png"}
    assert abstain.record["status"] == "abstain"


def test_pair_audit():
    keys = study.h.BOOKS
    assert study.rotation(keys * 2) == [2, 3, 0, 1]
    ledger = []
    for panel, n in zip(study.TRIALS, (96, 48)):
        for i in range(n):
            ok = {
                k: dict(
                    emitted=True,
                    exact=k in ("student", "full"),
                    joint=k in ("student", "full"),
                    top5=True,
                )
                for k in study.METHODS
            }
            for width in (1, 2):
                ledger.append(
                    dict(
                        panel=panel,
                        book=keys[i // (n // 2)],
                        methods=ok,
                        length=width,
                        input=True,
                        located=True,
                        printed=["early"] * width,
                    )
                )
    stats, choice = grade.evaluate(ledger)
    assert choice == dict(two_form_gain=True, suggestions={"1": True, "2": True})
    assert stats["initial"]["2"]["contrasts"]["bank"]["interval"] == [1, 1]
    assert check.enough([3, 0, 12, 4], [0, 0, 9, 4])
