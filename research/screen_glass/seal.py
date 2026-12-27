"""Close all source-address, PNG, EQG and actual answer files before grading."""

from io import BytesIO
from zipfile import ZipFile
from PIL import Image
import sys
from equisymbol.visual_dialogue import print_run, reading
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph
from . import study as g, panels, glass, collect
from .study import c


def rows(arm, spec):
    root = g.W / arm
    yield from c.consume(root / "cases.gz", spec["files"]["cases.gz"])


def image(z, k):
    raw = z.read(k + ".png")
    assert c.digest(raw) == k
    return glass.read(raw)


def resolution(z, seen, rec):
    values = []
    for field in ("eqg", "png"):
        h = rec[field]
        name = h + "." + field
        value = z.read(name)
        assert c.digest(value) == h
        seen.add(name)
        values.append(value)
    return values


def authenticate(arm, r, photo, source, archive, seen):
    assert {k: r[k] for k in photo} == photo and r["seconds"] > 0
    picture = image(source, r["source"])
    d = r["response"]
    if r["eqg"] is None:
        assert r["png"] is None and d["status"] in (
            "no_passage",
            "no_question",
            "question_limit",
            "delivery",
        )
        return False
    raw, screen = resolution(archive, seen, r)
    group = reading.opaque(raw)
    packet = Carrier.make(lexicon(), group)
    assert packet.payload == raw
    with Image.open(BytesIO(screen)) as im:
        assert print_run.recover(im, d["places"]) == group
    if arm == "plane":
        assert d["unknown"] == len(packet.unidentified)
        assert d["text"] == "".join(
            ch if ch is not None else "\ufffc" for ch in packet.characters
        )
        assert bool(d["valid"]) == (d["defined"] and d["status"] in ("stop", "close"))
    else:
        assert (
            d["status"] == "complete" and d["eqg"] == r["eqg"] and d["png"] == r["png"]
        )
        left, right = d["span"]
        assert (
            0 <= left < right <= len(d["passage"]) and len(group) == right - left <= 128
        )
        for pos, crop in zip(d["passage"][left:right], group.cells, strict=True):
            x, y, w, h = pos
            assert (
                0 <= x < w <= picture.width
                and 0 <= y < h <= picture.height
                and Glyph.from_image(picture.crop(pos)) == crop
            )
    return True


def main(*pins):
    assert len(pins) == len(collect.ARMS)
    t, b = g.begin(
        "seal",
        g.R / "seal.py",
        g.R / "collect.py",
        g.R / "panels.py",
        g.R / "glass.py",
        *(g.receipt(k) for k in collect.ARMS),
        "equisymbol/visual_dialogue/reading.py",
        "equisymbol/visual_dialogue/print_run.py",
        "equisymbol/visible_reply.py",
        "radial/stream_folio.py",
        "radial/ilm/tokens.py",
    )
    lookup = dict(zip(collect.ARMS, pins, strict=True))
    specs = {k: g.read(k, p) for k, p in lookup.items()}
    first = specs["basic"]
    assert all(
        all(x[k] == first[k] for k in ("panel", "trained", "predicted", "weights"))
        for x in specs.values()
    )
    data = g.read("panels", first["panel"])
    ix = list(c.consume(panels.ROOT / "index.gz", data["files"]["index.gz"]))
    counts = {}
    with ZipFile(
        c.check(panels.ROOT / "photos.zip", data["files"]["photos.zip"])
    ) as source:
        for arm, spec in specs.items():
            seen = set()
            with ZipFile(
                c.check(g.W / arm / "outputs.zip", spec["files"]["outputs.zip"])
            ) as z:
                status = [
                    authenticate(arm, r, q, source, z, seen)
                    for q, r in zip(collect.jobs(arm, ix), rows(arm, spec), strict=True)
                ]
                counts[arm] = dict(records=len(status), packets=sum(status))
                assert (
                    set(z.namelist()) == seen
                    and len(z.namelist()) == len(seen) == spec["assets"]
                )
                assert len(status) == spec["n"]
    assert sum(a["records"] for a in counts.values()) == 13 * len(ix)
    g.publish(
        "seal",
        t,
        b,
        outputs=lookup,
        counts=counts,
        documents=data["documents"],
        panel=first["panel"],
        trained=first["trained"],
        predicted=first["predicted"],
        weights=first["weights"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
