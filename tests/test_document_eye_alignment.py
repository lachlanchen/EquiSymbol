"""Independent sums over every increasing sequence, including ambiguous ones."""

from fractions import Fraction as F
from itertools import combinations, product
from math import exp, prod, log
import numpy as np
import pytest
from equisymbol.document_eye import alignment as a, observe as v


def atoms(w, p):
    n, m = len(w), len(p)

    def prior(A):
        link = prod(
            F(1, 8 ** (v - u - 1) if v - u <= 3 else 16 * n) for u, v in zip(A, A[1:])
        )
        return prod(w[i] for i in A) * link

    total = F(0)
    terms = {}
    for A in combinations(range(n), m):
        z = prior(A)
        total += z
        terms[A] = z * prod(p[j][i] for j, i in enumerate(A))
    return total, terms


def test_sum_and_max_are_distinct():
    e = a.Evidence(v.sharp([0, 0]), ["水"])
    trace = e.match("水", [1, 1])
    assert trace.addresses == (0,)
    assert trace.sites == () and trace.missing == (0,)
    assert exp(trace.log_path) == pytest.approx(0.5)
    assert exp(trace.log_mass) == pytest.approx(63 / 64 + 1 / 128)


def test_all_increasing_paths_and_derivative():
    gen = np.random.default_rng(272)
    for n in range(1, 11):
        for m in range(1, n + 1):
            w = [F(int(x), 17) for x in gen.integers(1, 17, n)]
            values = [
                [F(int(t), 31) for t in line] for line in gen.integers(1, 31, (m, n))
            ]
            total, paths = atoms(w, values)
            z = sum(paths.values())
            b = np.log(np.array(w, float))
            p = np.log(np.array(values, float))
            mass, path, ids, marginals = a.infer(b, p)
            assert exp(mass) == pytest.approx(float(z / total), rel=1e-12, abs=1e-24)
            assert exp(path) == pytest.approx(float(max(paths.values()) / z), rel=1e-12)
            assert paths[tuple(ids)] == max(paths.values())
            for j, i in enumerate(ids):
                part = sum(h for k, h in paths.items() if k[j] == i)
                assert marginals[j] == pytest.approx(float(part / z), rel=1e-12)
            shift = np.zeros_like(p)
            shift[-1, ids[-1]] = 1e-5
            gradient = (a.infer(b, p + shift)[0] - a.infer(b, p - shift)[0]) / 2e-5
            assert gradient == pytest.approx(marginals[-1], abs=1e-8)


def test_three_gap_cases_and_loose_jump():
    gen = np.random.default_rng(9812)
    for n in range(1, 13):
        w = gen.integers(1, 5, n)
        alpha = a.incoming(np.log(w))
        beta, indices = a.maximum(np.log(w))
        for j in range(n):
            if not j:
                assert np.isneginf(alpha[j]) and np.isneginf(beta[j])
                continue
            terms = [
                w[i] / (8 ** (j - i - 1) if j - i <= 3 else 16 * n) for i in range(j)
            ]
            assert exp(alpha[j]) == pytest.approx(sum(terms))
            assert exp(beta[j]) == pytest.approx(max(terms))
            assert terms[indices[j]] == max(terms)
    terms = np.full(8, -np.inf)
    terms[:2] = 0.0
    assert a.maximum(terms)[1][-1] == 0


def test_character_channels_normalize_with_aliases_and_jumps():
    img = v.sharp([0, 1, 2, 0, 2])
    img[0, 1] = 1
    img[0, v.K : v.K + 2] = 0.4, 0.6
    e = a.Evidence(img, ["Ａ", "a", "乙"])
    w = [0.22, 0.32, 0.07, 0.8, 0.5]
    assert e.match("A", w).log_mass == e.match("a", w).log_mass
    for m in [1, 2, 3]:
        total = sum(
            exp(e.match(q, w).log_mass) for q in product(["a", "乙", None], repeat=m)
        )
        assert total == pytest.approx(1.0, abs=1e-12)
    full = e.match(("Ａ", " ", None, "乙"), w)
    assert full.offsets == (0, 2, 3) and 2 in full.missing and not full.full
    longrow = v.sharp([0] + [1] * 156 + [2])
    att = a.Evidence(longrow, ["林", "何", "乔"]).match("林乔", [1] + [0] * 156 + [1])
    assert att.addresses == (0, 157)
    assert att.sites == (0, 157)


def test_conditional_location():
    t = a.Evidence(v.sharp([0, 1, 0, 1]), ["甲", "乙"])
    plain = t.match("甲乙", [1, 1, 1, 1])
    assert not plain.full
    chosen = t.match("甲乙", [0.999, 0.999, 0, 0])
    assert chosen.full and chosen.sites == (0, 1)
    other = t.match("甲乙", [0, 0, 0.999, 0.999])
    assert other.sites == (2, 3)


def test_length_unknown_and_extreme_inputs():
    e = a.Evidence(v.blank(4), ["京"])
    for q, flag, status in [
        ("京", False, "incomplete"),
        ("  ", True, "empty"),
        ("京" * 5, True, "short_page"),
        ("京" * 193, True, "length"),
    ]:
        x = e.match(q, np.ones(e.n), complete=flag)
        assert x.reason == status and not x.sites and x.rank()[0] < 0
    assert e.match([None], np.ones(e.n)).sites == ()
    assert not e.match("京", np.ones(e.n)).sites
    with pytest.raises(ValueError):
        e.match("京", [0, 1, np.nan, 0])
    mat = np.full((192, 192), -70.0)
    mass, logp, s, prob = a.infer(np.full(192, log(1 / 256)), mat)
    assert mass == pytest.approx(-70.0 * 192) and logp == 0
    assert (s == np.arange(192)).all() and min(prob) > 1 - 1e-9


def test_actual_opaque_packet_controls_alignment():
    from types import SimpleNamespace
    from PIL import Image
    from equisymbol.document_eye import pages, session
    from radial.stream_folio import png
    from radial.ilm.tokens import lexicon
    from equisymbol.visible_reply import Carrier

    net = SimpleNamespace(labels=["甲", "乙"])
    pic = Image.new("RGB", (52, 24), "white")
    pic.paste((60, 10, 6), (1, 1, 18, 19))
    pic.paste((115, 27, 32), (24, 4, 31, 12))
    view = v.View(
        pic.size,
        np.array([[10.0, 10.0, 18.0, 18.0], [34.0, 10.0, 20.0, 20.0]], np.float32),
        v.sharp([0, 1]),
        2,
    )
    page = pages.Page(pic, view, "photograph", "test", pages.identity(pic))
    answer = SimpleNamespace(source=page, posterior=np.ones((2, 1)))
    word = pages.printed(pages.bitmap("甲"))
    # A printed question cell and the writing vocabulary are distinct formats.
    unknown = Carrier.make(lexicon(), word)
    arbitrary = {"written.eqg": unknown.payload}
    record = {"answer": {"valid": True, "text": "乙"}}
    session.trace_reply(net, answer, record, arbitrary)
    if unknown.characters == (None,):
        assert not record["trace"]["sites"]
    from radial.stream_folio import Folio
    from radial.stream_raster import Tiles
    from pathlib import Path

    canonical = Folio.typed("甲", Tiles.load(Path("models/glyph-stream/tiles")))
    carrier = Carrier.make(lexicon(), canonical)
    assert carrier.characters == ("甲",)
    files = {"written.eqg": carrier.payload}
    session.trace_reply(net, answer, record, files)
    assert record["trace"]["sites"] == (0,)
    saved = Carrier.receive(lexicon(), files["marks.eqg"])
    assert saved.ink == page.take([0]) and saved.ink != canonical
    assert png(pic) != files["marks.png"]
