import pytest
import numpy as np
from PIL import Image
from radial.stream_folio import Glyph, Folio
from radial.stream_recurrence import (
    LocalLaw,
    RecurrentSign,
    START,
    REPEAT,
    OTHER,
    combine,
    ranked,
    ordered_unique,
    R,
)
from research.stream_bronze import imported
from research.stream_mixed_material import language
from research.train_stream_recurrence import symbol_prior, encode, select


def fixture():
    words = ["明耳月明", "耳有有", "人月月", "月月耳", "有明月"]
    alphabet, prior, frequencies = symbol_prior(words, ["子也"])
    x, _ = encode(words, alphabet, len(prior))
    return RecurrentSign(alphabet, prior, LocalLaw(len(alphabet) + START, len(prior)), x, 0.25), x, words


def test_paths():
    m, x, w = fixture()
    assert x[0, R + 2] == REPEAT
    assert x[2, R - 1] == m.lex["耳"]
    a, _ = encode(w, m.alphabet, len(m.prior), True)
    assert len(a) == sum(len(set(s)) for s in w)
    assert select(m, a)["neural"] in (0, 0.25, 0.5, 0.75, 1)
    for t in m.distributions(a[:, :-1]):
        assert (t > 0).all()
        np.testing.assert_allclose(t.sum(1), 1, rtol=0, atol=1e-12)
    names, paths = m.decode([2, 0, 1])
    assert m.code.recover(paths).ids == (2, 0, 1) and names[0] == m.labels[2]


def test_evidence():
    m, x, words = fixture()
    _, j = language()
    g = Glyph.from_image(Image.new("RGBA", (12, 19), (1, 2, 4, 183)))
    label = Glyph.from_image(g.original(), text="月", confidence=1.0)
    s, project, ok, missing = imported(
        j.alphabet.spelling, {"[UNK-00111-0]": label}, "[UNK-00111-0]耳月[UNK-00111-0]有[UNK-00100-0]"
    )
    assert project == "\ufffc耳月\ufffc有\ufffc" and len(ok) == 2 and len(missing) == 1
    ev = m.observe(j, [s], g)
    assert ev[0].window[R + 2] == REPEAT and ev[0].window[R + 4] == OTHER
    t = Folio((s.cells[1], g, s.cells[2], g))
    a = m.suggest(j, [s, t], g)
    b = m.suggest(j, [t, s, s], g)
    assert a.unique == b.unique == 2 and a.paths == b.paths and a.scores == b.scores
    preview = m.preview(t, g, a)
    assert preview.cells[1].suggested == a.ranked[0]
    assert preview.cells[1].text is None and preview.fingerprint == t.fingerprint
    assert j.encode(preview).words == j.encode(t).words
    with pytest.raises(ValueError):
        m.observe(j, [s], s.cells[1])


def test_prior_counted_once():
    pr = np.log(np.array([0.8, 0.2]))
    law = np.log(np.array([[0.6, 0.4], [0.6, 0.4]]))
    for score in (law[0], combine(law, pr, False)):
        assert ranked(score, 1) == [0]
    assert ranked(combine(law, pr), 1) == [1]
    assert ranked(np.zeros(4), 2) == [0, 1]
    with pytest.raises(ValueError):
        ordered_unique([])
    with pytest.raises(ValueError):
        combine(law * float("inf"), pr)
