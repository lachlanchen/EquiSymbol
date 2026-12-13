from dataclasses import replace
import pytest
import torch
import numpy as np

from radial.stream_folio import Folio, Glyph
from radial.stream_nom_reader import Index, Reader, quantize, reconstruct
from research.stream_nom_type import addresses


def test_double_ranking():
    rng = torch.Generator().manual_seed(4052)
    for n in [4, 5, 13, 380]:
        v = torch.nn.functional.normalize(torch.randn(n, 17, generator=rng))
        q = torch.nn.functional.normalize(torch.randn(256, 17, generator=rng))
        for n0 in [2, n - 1, n]:
            engine = Index(v, n0)
            first = engine.ranks(q)
            for shift in [0.0] if n0 == n else [-0.12, 0, 0.08]:
                ranked = first.decide(shift, (0.3, 0.4))
                grid = (q @ v.T).numpy().astype("d")
                grid[:, n0:] += shift
                order = np.argsort(-grid, axis=1, kind="stable")
                assert ranked.rows == tuple(order[:, 0].tolist())
                assert engine.read_addresses(ranked) == ranked.rows
                ab = np.take_along_axis(grid, order[:, :2], axis=1)
                assert np.array_equal(np.array(ranked.leads), ab[:, 0] - ab[:, 1])
                assert list(ranked.accepted) == [
                    z >= ([0.3, 0.4][int(j >= n0)])
                    for z, j in zip(ranked.evidence(), ranked.rows, strict=True)
                ]
                if shift == 0:
                    assert ranked.rows == engine.bank.predict(q).addresses


def test_boundaries_and_ties():
    p = Index(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]), 2)
    c = p.ranks(torch.tensor([[1.0, 0.0]]))
    assert c.decide().rows == (0,) and c.decide().leads == (0.0,)
    assert c.decide(0.04).rows == (2,) and c.decide(0.04).leads == (0.0,)
    assert c.decide(0.04, (None, 1.0)).accepted == (True,)
    assert c.decide(0.04, (None, 1.01)).accepted == (False,)
    assert c.decide(0.04, (None, None)).accepted == (False,)
    with pytest.raises(ValueError):
        c.decide(float("nan"))
    assert p.ranks(torch.empty(0, 2)).decide().rows == ()


def test_readings_can_be_replaced():
    pic = Folio((Glyph(1, 1, b"\x04\x00\x23\x10", suggested="甲"),))
    code = Index(torch.eye(3), 2)
    reader = Reader(None, code, 0.0, (None, None))
    r = code.ranks(torch.tensor([[0.0, 0.0, 1.0]])).decide()
    for book in ("甲乙明", "ab𠀀"):
        for masked in [True, False]:
            z = reader.attach(pic, r, book, hide_uncertain=masked)
            assert z.cells[0].rgba == pic.cells[0].rgba
            assert z.cells[0].text is None and z.cells[0].suggested == (None if masked else book[2])
    with pytest.raises(ValueError):
        reader.attach(pic, replace(r, packet=b"\0" * len(r.packet)), "ABC")
    with pytest.raises(ValueError):
        reader.attach(pic, r, "CCC")
    with pytest.raises(ValueError):
        reader.attach(pic, replace(r, bank="x"), "abc")


def test_compression():
    n = torch.tensor([[0.5, 0.25, 0.75], [1.0, -0.6, 0]])
    code = quantize(n)
    assert code.tolist() == [[85, 42, 127], [127, -76, 0]]
    assert torch.allclose(reconstruct(code).norm(dim=1), torch.ones(2))
    with pytest.raises(ValueError):
        quantize(torch.zeros(2, 3))
    with pytest.raises(ValueError):
        reconstruct(torch.tensor([[-128, 127]], dtype=torch.int8))


def test_only_font_availability_adds_positions():
    a, e = addresses("AC", ["CBA", "DEB", "E"])
    assert a[:3] == "ACB" and e == [3, 5, 5] and set(a[3:]) == set("DE")
    assert (a, e) == addresses("AC", ["B", "ED", "DE"])


def test_calibration_refuses_inseparable_groups():
    from research.build_stream_nom_reader import calibration

    assert calibration([1.0, 1.0, 0.1], [True, False, True])["cut"] is None
    assert calibration([0.2, 0.4] + [0.3] * 14, [False, True] + [True] * 14)["n"] == 16
    assert calibration([0.2, 0.4] + [0.3] * 10, [False, True] + [True] * 10)["cut"] == 0.3
    assert calibration([], [])["cut"] is None


def test_preference_order():
    from research.build_stream_nom_reader import policy, ARMS

    base = {k: [dict(rate=0.3, matched=100, offset=q) for q in [0.1, 0.0, -0.1]] for k in ARMS}
    val = policy(base)
    assert val["arm"] == "append" and val["choices"]["append"]["offset"] == 0
    base["blend_broad"][-1]["rate"] = 0.29
    assert policy(base)["arm"] == "blend_broad"


def test_accounting_unknown_and_extra():
    from research.grade_stream_nom_reader import measure, memberships

    truth = ["𠀀", "字", ""]
    groups = [memberships(t, set(), {"字"}, {"字", "𠀀"}, {"uncertain": False}) for t in truth]
    assert "high_novel" in groups[0] and "high_available" in groups[0] and "high" not in groups[-1]
    t = measure(truth, "人𠀀文", [True, True, False], {0: 1, 1: 2}, groups)
    assert [
        t[k] for k in ("reference", "all", "assigned", "high_named", "all_right", "false", "edit")
    ] == [2, 3, 2, 1, 1, 1, 2]


def test_mask_counts_unmatched_crops():
    from research.grade_stream_nom_reader import admit

    w = dict(
        verified=True,
        forced=dict(high=4822, high_ordered=4808, high_right=1400),
        masked=dict(high_named=756, high_right=700, assigned=3000, all_right=2699),
        change=0.1,
        improved=4,
    )
    assert admit(w)["offer"] and not admit(w)["name"]
    w["masked"]["all_right"] += 1
    assert admit(w)["name"]
    w["improved"] = 2
    assert not admit(w)["name"]


def test_independent_census_and_address_rebuild():
    from research import recount_stream_nom_reader as check
    from research import stream_manuscript_order as o
    from radial.stream_factor_code import Factors
    from base64 import b64encode
    from rapidfuzz.distance import Levenshtein

    for text in ["A", "ABC", "CT𠀀𠀀", "天文", ""]:
        for label in ["A𠀀", "", "CBT"]:
            assert check.edits(text, label) == Levenshtein.distance(text, label)
    rng = np.random.default_rng(897)
    for _ in range(80):
        chars = [dict(bbox_px=[int(x), 0, 5, 4]) for x in rng.integers(0, 10, 8)]
        rect = [[int(x), 0, int(x) + 6, 4] for x in rng.integers(0, 10, 18)]
        truth = o.xyxy([z["bbox_px"] for z in chars])
        pairs = o.measure(truth, rect)["chain"]
        assert check.aligned(chars, rect, pairs) == dict(pairs)
    for n in [11, 100, 37000, 89000]:
        book = "".join(chr(0x20000 + i) for i in range(n))
        addrs = [0, 2, n - 1]
        check.reproduce(
            dict(text="".join(book[i] for i in addrs), address=b64encode(Factors(n).pack(addrs))), book
        )


def test_ink_and_projection_are_separate():
    from radial.stream_nom_projection import Projection, html
    from types import SimpleNamespace
    from base64 import b64decode
    from io import BytesIO
    import re
    from PIL import Image

    sample = Folio((Glyph(1, 1, bytes((0, 22, 239, 12))), Glyph(2, 1, bytes([27] * 8))))
    x = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    mock = SimpleNamespace(views=lambda observations: {"central": x})
    model = Projection(Reader(mock, Index(torch.eye(3), 2), 0, (None, 0.4)), "<甲𠀀", False, "fixture")
    chosen = model(sample)
    assert chosen["mask"] == [True, False] and chosen["suggested"] == ["𠀀", None]
    content = html(sample, chosen, lang="en").decode()
    assert (
        "𠀀" in content
        and "&lt;" in content
        and 'title="U+20000"' in content
        and "<script" not in content
    )
    data = re.findall(r'data:image/png;base64,([^"]+)"', content)
    for b, c in zip(data, sample.cells, strict=True):
        with Image.open(BytesIO(b64decode(b))) as im:
            assert im.tobytes() == c.rgba
    with pytest.raises(ValueError):
        html(Folio(sample.cells[::-1]), chosen)
