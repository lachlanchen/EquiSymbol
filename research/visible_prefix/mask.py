"""Render an unlabelled reading panel before comparing directions."""

from collections import defaultdict
from io import BytesIO
from PIL import Image
import sys
from research.glyph_citations.mask import board
from . import study as s, seal
from .study import prev, p, c

CARDS = s.W / "cards"


def previous():
    item = prev.read("result", s.BEFORE)
    prev.read("recount", s.CHECK)
    records = list(c.consume(prev.W / "grades.jsonl.gz", item["private"]))
    assert len(records) == 64 and all(x["id"] == i for i, x in enumerate(records))
    return records


def panel():
    pools = defaultdict(list)
    for meta, old in zip(s.source()["cases"], previous(), strict=True):
        assert meta["ordinal"] == old["id"] and meta["book"] == old["book"]
        a, b = old["turns"]
        assert sorted(a["target"]) == sorted(b["target"])
        if len(set(a["target"])) == 2:
            pools[old["book"]].append(
                (c.digest("visible-prefix:" + meta["png"]), old["id"])
            )
    assert len(pools) == 2 and sum(map(len, pools.values())) == 42
    return sorted(i for items in pools.values() for _, i in sorted(items)[:8])


def render(info, save=False):
    if save:
        CARDS.mkdir(mode=0o700)
    keys = {}
    private = set()
    selected = panel()
    rows = seal.rows(info)
    with seal.packets(info) as z:
        for i in selected:
            for turn in rows[i]["turns"]:
                for side in ("forward", "reverse"):
                    index = (i, turn["language"], side)
                    if not turn["second"]:
                        keys[index] = None
                        continue
                    files = turn["second"][side]["meta"]["files"]

                    def get(name, files=files):
                        return seal.fetch(z, set(), files[name], name.split(".")[-1])

                    with Image.open(BytesIO(get("question.png"))) as q, Image.open(
                        BytesIO(get("observed.png"))
                    ) as seen:
                        image = board(q, seen, p.reading.opaque(get("words.eqg")))
                    h = c.digest(image)
                    keys[index] = h
                    path = CARDS / (h + ".png")
                    if save and h not in private:
                        with path.open("xb") as out:
                            out.write(image)
                    c.check(path, h)
                    private.add(h)
    assert {x.name for x in CARDS.iterdir()} == {h + ".png" for h in private}
    return keys, dict(
        pages=len(selected),
        logical=len(keys),
        unavailable=sum(x is None for x in keys.values()),
        distinct=len(private),
        cards=c.digest("".join(sorted(private))),
    )


def main(pin):
    t = s.start("mask")
    info = seal.read(pin)
    _, meta = render(info, save=True)
    s.publish(t, "mask", pin, sealed=pin, before=s.BEFORE, recount=s.CHECK, **meta)


if __name__ == "__main__":
    main(*sys.argv[1:])
