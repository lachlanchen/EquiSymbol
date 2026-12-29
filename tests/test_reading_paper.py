from io import BytesIO
import itertools
import numpy as np
import pytest
from PIL import Image
import torch

from equisymbol.reading_on import print_grid as g, pigment as p, lens
from equisymbol.visual_dialogue import print_run
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph
import test_reading_on_live as live_fixture


@pytest.fixture(scope="module")
def rig():
    return live_fixture.rig.__wrapped__()


def rand(n):
    x = np.random.default_rng(7538).integers(2, size=(n, 32, 32), dtype=np.uint8)
    return x, np.packbits(x.reshape(n, -1), axis=1)


def test_enumerate_equal_windows():
    pats, bank = rand(4)
    pic = np.zeros((99, 101), np.uint8)
    for i, (x, y) in enumerate([(0, 0), (35, 23), (69, 67), (1, 66), (34, 66)]):
        pic[y : y + 32, x : x + 32] = pats[i % 4]
    measured = sorted(g.find(pic, bank).tolist())
    names = {m.tobytes(): n for n, m in enumerate(pats)}
    truth = []
    for y in range(68):
        for x in range(70):
            k = names.get(pic[y : y + 32, x : x + 32].tobytes())
            if k is not None:
                truth.append([y, x, k])
    assert measured == truth and len(measured) == 5


def test_bellman_cover():
    rng = np.random.default_rng(7193)
    for _ in range(180):
        ink = rng.random(107) < 0.04
        starts = {
            int(i): int(rng.integers(1, 4))
            for i in sorted(rng.choice(76, 8, replace=False))
            if ink[i : i + 32].any()
        }
        solutions = []
        for n in range(4):
            for path in itertools.combinations(starts, n):
                if all(x + 32 <= y for x, y in zip(path, path[1:])) and all(
                    any(x <= i < x + 32 for x in path) for i in np.flatnonzero(ink)
                ):
                    solutions.append((sum(starts[x] for x in path), path))
        pred = g.lines(ink, starts)
        if not solutions:
            assert pred is None
        else:
            top = max(solutions)[0]
            assert pred.pixels == top and (top, pred.tops) in solutions
            assert pred.tied == (sum(t == top for t, path in solutions) > 1)


def test_wrap_first_line_space_and_final_width():
    pats, bank = rand(3)
    pic = np.zeros((113, 141), np.uint8)
    boxes = []
    for i, k in enumerate((0, None, 1, 2, None, 0, 2, 2)):
        y, x = 6 + i // 3 * 35, 21 + i % 3 * 32
        if k is not None:
            pic[y : y + 32, x : x + 32] = pats[k]
        boxes.append((x, y, x + 32, y + 32))
    loc = g.Grid(bank).locate(Image.fromarray(254 - 230 * pic))
    assert loc.status == "ready" and loc.boxes == tuple(boxes)
    assert loc.matched == loc.foreground == int(pic.sum())
    pic[-1, 0] = 1
    assert g.Grid(bank).locate(Image.fromarray(255 - 255 * pic)).status == "incomplete"


def test_symmetric_silhouettes_and_defer():
    a = np.zeros((2, 32, 32), np.uint8)
    a[0, 8, 8] = 1
    a[1, 9, 8] = 1
    grid = g.Grid(np.packbits(a.reshape(2, -1), axis=1))
    pic = Image.new("RGBA", (100, 80), (0, 0, 0, 0))
    assert grid.locate(pic).status == "blank"
    pic.putpixel((25, 42), (0, 0, 0, 255))
    assert grid.locate(pic).status == "ambiguous"
    pats, bank = rand(3)
    bad = Image.fromarray(255 - 255 * np.hstack([pats[0], pats[2]]))
    assert g.Grid(bank[:1]).locate(bad).status == "unsupported"
    with pytest.raises(ValueError):
        g.Grid(np.repeat(bank[:1], 2, axis=0))


def colored(pic, data):
    mask = np.asarray(pic.convert("L")) < 128
    return Image.fromarray(
        np.where(
            mask[:, :, None],
            np.array(data, np.uint8),
            np.array([232, 226, 254], np.uint8),
        )
    )


def test_recover_pigment_and_unseen(rig):
    rgb = Image.new("RGB", (224, 56), "white")
    for i, ch in enumerate("山水木山火山"):
        c = colored(lens.paint(ch).original(), [47, 16 * i, 14])
        rgb.paste(c, (16 + i * 32, 8))
    rgb.putpixel((16 + 2 * 32, 8), (14, 31, 55))
    reader = p.Reader(rig)
    sense, loc = reader.field(rgb)
    assert loc["status"] == "ready"
    ask = lens.direct("水")
    with torch.inference_mode():
        page = lens.Page.open(rig.room, p.project(sense), ask)
    assert page.passage[0] == page.passage[3] == page.passage[5]
    assert len(page.local) == 1
    a, b = page.passage[2:4]
    rec = dict(
        length=3,
        stop="eos",
        marks=[a, b, b],
        trace=[
            (a, 1, 5, 0.42, 0.31, 0.0, 1.0, 0.0),
            (b, 2, 6, 0.83, 0.71, 0.07, 1.0, 0.73),
            (b, 0, -1, 0.99, 0.82, 0.82, 1.0, 0.0),
            (0, 0, -1, 0.9, 0.9, 0.9, 1.0, 0.0),
        ],
    )
    payload, raw, events, _ = p.display(page, rec, dict(source=sense, question=ask))
    stream = Carrier.receive(lexicon(), payload).ink
    assert stream.cells == (*sense.ink.cells[2:4], lens.paint("山"))
    assert (
        stream.cells[1] != sense.ink.cells[0]
        and events[1]["image"] != events[2]["image"]
    )
    with Image.open(BytesIO(raw)) as im:
        assert print_run.recover(im, [e["rect"] for e in events[:-1]]) == stream
    with pytest.raises(ArithmeticError):
        p.resolve(dict(source=sense), lens.paint("水"), events[1])


def test_application_shapes(rig):
    reader = p.Reader(rig)
    expected = rig.read("山水木火山木", "水", compose=True, limit=9)
    a, b = (
        colored(lens.direct(t).picture, [33, 55, 83]) for t in ("山水木火山木", "水")
    )
    actual = reader.read(a, b, limit=9)
    assert all(x["form"] == "registered" for x in actual.report["fields"].values())
    assert actual.report["stop"] == expected.report["stop"]
    assert [(t["outline_image"], t["op"]) for t in actual.report["trace"][:-1]] == [
        (t["image"], t["op"]) for t in expected.report["trace"][:-1]
    ]
    for part, original in [("source", a), ("question", b)]:
        assert all(
            Glyph.from_image(original.crop(tuple(rect))) == mark
            for rect, mark in zip(
                actual.report["fields"][part]["boxes"],
                Carrier.receive(lexicon(), actual.files[part + ".eqg"]).ink.cells,
                strict=True,
            )
        )


def test_sealed_colour_roundtrip(rig):
    import json
    from research.reading_paper import study as s, seal, optical

    net = p.Reader(rig)
    units = tuple(
        b"".join(p.outline(glyph) for glyph in lens.direct(v).ink.cells)
        for v in ("山水火木山", "山火")
    )
    tapes = tuple(s.release.emit(v)[0] for v in units)
    output = [s.coloured(unit) for unit in units]
    images = [x[0] for x in output]
    reports = [
        optical.measure(net.grid, i, v, b)
        for v, (i, b) in zip(units, output, strict=True)
    ]
    assert all(x["addresses"] and x["shapes"] for x in reports)
    row = json.loads(json.dumps({"views": {"colour": reports}}))
    for scene, req in [
        ("registered", net.read(*map(s.image, images))),
        ("anonymous", rig.read(*tapes, compose=True)),
    ]:
        result = seal.check(
            req.report,
            req.files,
            (row, tapes, images),
            scene,
            rig.stamp,
            rig.room.lookup,
        )
        assert result["length"] == req.report["length"]
        assert result["stop"] == req.report["stop"]
        if req.report["length"]:
            req.report["trace"][0]["image"] = "0" * 64
            with pytest.raises(AssertionError):
                seal.check(
                    req.report,
                    req.files,
                    (row, tapes, images),
                    scene,
                    rig.stamp,
                    rig.room.lookup,
                )


def test_comparison_penalizes_caps_and_bad_photos():
    from base64 import b64encode
    from research.reading_paper import grade, study as s

    raw = bytes(128)
    token = b64encode(raw).decode()
    row = dict(
        key=dict(panel="historic", i=0),
        batch={"display": s.c.digest(raw), "stop": "eos", "length": 1},
        arms=dict(
            anonymous=dict(
                stop="eos", bits=[token], ms=1, length=1, display=s.c.digest(raw)
            ),
            legacy=dict(stop="rejected", ms=10),
            registered=dict(stop="cap", bits=[token], ms=2, length=1),
        ),
    )
    ref = dict(panel="historic", i=0, canonical=token, alternatives=[token])
    result = grade.compare(row, ref)
    assert result["scores"]["anonymous"]["best_edit"] == 1
    assert result["scores"]["legacy"]["best_edit"] == 0
    assert (
        result["scores"]["registered"]["exact"] == 0
        and not result["scores"]["registered"]["same"]
    )
    assert result["batch"]
    summary = grade.results(
        [{**result, "key": {"i": i}} for i in range(64)], np.random.default_rng(s.SEED)
    )
    assert summary["registered_minus"]["anonymous"]["best_edit"]["lo"] == -1
