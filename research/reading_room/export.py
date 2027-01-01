"""Check an application release against fresh command-line runs and the public in-process API."""

from __future__ import annotations

from io import BytesIO
import sys

from PIL import Image

from equisymbol import paired_stream, paragraph_png
from equisymbol.day.read_cells import Eye
from research.visual_dialogue import common as c
from .browser import ROOT, WORK, SIGNS, LONG, first, sources, check_matches
from radial.stream_folio import Folio


def check_png(raw, strip, boxes):
    with Image.open(BytesIO(raw)) as f:
        im = f.convert("RGBA")
        assert f.format == "PNG"
        for box, cell in zip(boxes, strip.ink.cells, strict=True):
            measured = im.crop(box)
            assert measured.size == (cell.width, cell.height)
            assert measured.tobytes() == cell.rgba


def compare(eye, item, source, name, ref, pair):
    q = c.read(item / "reading.json")
    assert not item.stat().st_mode & 0o077
    assert set(q["files"]) == {p.name for p in item.iterdir()} - {"reading.json"}
    for key, sha in q["files"].items():
        c.check(item / key, sha)
    # Original samples in the room, including the ordinary reading failures.
    live = eye.read(source)
    meta = live.record
    for key in (
        "input",
        "strips",
        "changed",
        "camera_used",
        "same_shape",
        "inserted",
        "release",
        "reopened",
    ):
        assert q["reading"][key] == meta[key]
    assert meta["camera_used"] == ref["pictured"] and meta["input"] == ref["input"]
    a, b = live.observed, live.proposed
    assert len(a) == len(b) == ref["letters"]
    for k, m, s in (("observed", "page", a), ("proposed", "answer", b)):
        assert c.digest(s.eqg) == ref[k] == q["files"][k + ".eqg"]
        assert (item / (k + ".png")).read_bytes() == s.png
        check_png(s.png, s, meta["strips"][m]["boxes"])
        if s.framed:
            assert Folio.read((item / (k + "-framed.png")).read_bytes()) == s.ink
        if s.text is not None:
            assert (item / (k + ".txt")).read_text() == s.text
            assert c.read(item / (k + ".ids.json")) == list(s.ids)
        else:
            assert (
                not (item / (k + ".txt")).exists()
                and not (item / (k + ".ids.json")).exists()
            )
    coverage = check_matches({"page": a.ink, "answer": b.ink}, meta["same_shape"])
    assert coverage == ref["coverage"]
    if live.page:
        assert (item / "paragraph.png").read_bytes() == live.page
        assert paragraph_png.load(live.page) == live.proposed.ink
    if pair:
        assert live.paired == (item / "both.eqr").read_bytes() == pair.read_bytes()
        assert paired_stream.parts(live.paired) == (a.eqg, b.eqg)
        assert eye.read(live.paired).paired == live.paired
    else:
        assert live.paired is None and not (item / "both.eqr").exists()
    stdout = c.read(item.with_suffix(".stdout"))
    assert (
        stdout["marks"] == ref["letters"] and stdout["camera_used"] == ref["pictured"]
    )
    assert stdout["changed"] == ref["altered"] and stdout["text"] == b.text
    assert bool(stdout["paired"]) == bool(live.paired) and bool(
        stdout["paragraph"]
    ) == bool(live.page)
    return dict(
        name=name,
        source=c.sha(source),
        reaction=meta["input"],
        marks=len(a),
        changed=len(meta["changed"]),
        camera=meta["camera_used"],
        files=q["files"],
    )


def run(pin, tag):
    import torch

    torch.set_num_threads(1)
    t = c.start()
    assert tag.isascii() and tag.isalnum()
    assert int(c.cost(t)["memory.max"]) <= 10 << 30
    results = ROOT / "reader/result.json"
    result = c.read(results, pin)
    assert result["verified"] and result["bindings"] == sources()
    for f, h in result["files"].items():
        c.check(results.parent / f, h)
    api = Eye()
    desk = results.parent / "desktop"
    path = WORK / tag
    index = {r["name"]: r for r in result["results"]["desktop"]["rows"]}
    files = c.pins(
        [__file__, results, "tools/equisymbol", "equisymbol/day/read_cells.py"]
    )
    # Use repository-relative names in the public receipt.
    files["research/reading_room/export.py"] = files.pop(__file__)
    checks = {}
    public = first()
    for lang in ("en", "zh"):
        pair = desk / (lang + "-picture.eqr")
        image = desk / (lang + "-picture-page.png")
        with Image.open(BytesIO(public[lang][1])) as original, Image.open(
            image
        ) as clip:
            assert (
                clip.size == original.size
                and clip.convert("RGBA").tobytes() == original.convert("RGBA").tobytes()
            )
        for key, src in (("picture", image), ("paired", pair)):
            name = lang + "-" + key
            checks[name] = compare(api, path / name, src, name, index[name], pair)
        # Text and native IDs must decode into precisely the typed input cells.
        typed = api.read(public[lang][0]["sources"][0])
        assert c.digest(typed.proposed.eqg) == index[lang + "-typed"]["proposed"]
        assert api.read(typed.proposed.ids).proposed.eqg == typed.proposed.eqg
    drawing = c.check(desk / "drawings-page.eqg", SIGNS)
    checks["drawings"] = compare(
        api, path / "drawings", drawing, "drawings", index["drawings"], None
    )
    assert index["drawings"]["unidentified"] == 2
    brush = desk / "brush-page.png"
    checks["brush"] = compare(
        api, path / "brush", brush, "brush", index["brush"], path / "brush/both.eqr"
    )
    assert LONG in result["bindings"].values()
    assert c.cost(t)["wall_s"] < 1800
    c.verify(files)
    print(
        c.save(
            ROOT / "export.json",
            dict(checks=checks, bindings=files, verification=c.cost(t)),
        )
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
