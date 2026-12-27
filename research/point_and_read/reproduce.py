"""Recompute the reserved identities and check every photograph against its text."""

import hashlib
from itertools import combinations
import sys
from PIL import ImageChops
from radial.stream_folio import png
from equisymbol.visual_dialogue import ink, atlas_book
from . import study as s
from .study import c


def key(x):
    return hashlib.sha256(x.encode("utf-8")).digest()


def main(pin):
    t, b = s.begin("reproduction", s.R / "reproduce.py", s.path("reservation"))
    d = s.read("reservation", pin)
    old = s.prior.read("reservation", s.PREVIOUS)
    page = atlas_book.Atlas()
    denied = set("馬日山木水火") | {p["head"] for p in old["panel"]}
    inventory = {h: {r["raster"] for r in z.pictures} for h, z in page.entries.items()}
    blocked = set().union(*(inventory.get(k, set()) for k in denied))
    family = 0
    for _, h in sorted((key("point-v1/" + h), h) for h in page.entries):
        cells = inventory[h]
        letters = page.lookup(h).pictures
        if (
            h in denied
            or len(cells) < 2
            or len(cells) < len(letters)
            or not cells.isdisjoint(blocked)
        ):
            continue
        picked = d["people"][family]
        assert h == picked["head"] and cells == set(picked["rasters"])
        labels = {z["stage"] for z in letters}
        assert (
            min(
                (key("which-v1/" + h + "/" + u + "/" + v), [u, v])
                for u, v in combinations(sorted(labels), 2)
            )[1]
            == picked["pair"]
        )
        assert (
            min(
                (key("missing-v1/" + h + "/" + u), u)
                for u in s.volume.STAGES
                if u not in labels
            )[1]
            == picked["missing"]
        )
        assert picked["pictures"] == {
            item.field: item.ink.digest for item in s.prior.table(page, h).rows
        }
        denied.add(h)
        blocked.update(cells)
        family += 1
        if family == 96:
            break
    assert family == len(d["people"]) and family >= 64
    assert d["train"] == sorted(
        x for x, a in inventory.items() if x not in denied and a.isdisjoint(blocked)
    )
    idx = 0
    imgs = 0
    for i, p in enumerate(d["people"]):
        a, z = p["pair"]
        for language in ("en", "zh"):
            for label, fields in [
                ("first", [a, z]),
                ("second", [z, a]),
                ("absent", [a, p["missing"]]),
            ]:
                q = d["cases"][idx]
                assert (
                    q["index"],
                    q["lang"],
                    q["fields"],
                    q["order"],
                    q["family"],
                ) == (idx, language, fields, label, i)
                assert p["head"] in q["text"]
                terms = [
                    s.volume.STAGES[u].rsplit(" ", 1)[int(language == "zh")]
                    for u in fields
                ]
                assert 0 <= q["text"].find(terms[0]) < q["text"].find(terms[1])
                im = ink.snapshot(q["text"])
                im2 = ink.snapshot(q["text"], serif=True, damage=1 + (i // 6) % 6)
                box = tuple(q["box"])
                glyph = ink.letter(p["head"])
                assert (
                    im.crop(box).tobytes()
                    == ink.shape(glyph.width, glyph.height, glyph.rgba)[0].tobytes()
                )
                views = {"standard": im, "serif": im2}
                if label != "absent":
                    blank = im.copy()
                    blank.paste("white", box)
                    diff = ImageChops.difference(blank, im).getbbox()
                    assert (
                        diff
                        and box[0] <= diff[0] < diff[2] <= box[2]
                        and box[1] <= diff[1] < diff[3] <= box[3]
                    )
                    views["erased"] = blank
                assert set(views) == set(q["files"])
                for version, picture in views.items():
                    assert (
                        png(picture)
                        == c.check(
                            s.BANK / f"{idx}-{version}.png", q["files"][version]
                        ).read_bytes()
                    )
                    imgs += 1
                idx += 1
    assert idx == 6 * family == len(d["cases"]) and imgs == 16 * family
    s.publish(
        "reproduction",
        t,
        b,
        reservation=pin,
        families=family,
        photographs=imgs,
        questions=idx,
        training=len(d["train"]),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
