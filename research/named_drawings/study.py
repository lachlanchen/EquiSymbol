from pathlib import Path
import os
from research.visual_dialogue import common as c
from equisymbol.visual_dialogue import atlas_book as atlas, named_drawings as m, volume

SEED = 20261227
A = c.BASE / "named-drawings"
W = c.HOME / "named-drawings"
R = Path("research/named_drawings")
S = Path("equisymbol/visual_dialogue")
M = Path("models/glyph-stream/named-drawings")
PLAN = "9ab9895a447ef112f056126cf45aca55c013a22a2b533ad4fdaed4798fa07f9f"
DATA = W / "questions.npz"
BANK = W / "queries"
N = 24576


def path(name):
    return A / (name + ".json")


def begin(name, *files, gpu=False):
    t = c.start()
    assert not path(name).exists()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    c.check(A / "protocol.md", PLAN)
    c.check("docs/forms.html", atlas.PIN)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert W.stat().st_mode & 0o077 == 0
    return t, c.common() | c.pins(
        [
            A / "protocol.md",
            "docs/forms.html",
            R / "study.py",
            R / "__init__.py",
            S / "atlas_book.py",
            S / "volume.py",
            S / "named_drawings.py",
            S / "visual_order.py",
            *files,
        ]
    )


def publish(name, t, bound, **values):
    c.verify(bound)
    print(
        name,
        c.save(path(name), dict(stage=name, cost=c.cost(t), bindings=bound, **values)),
        flush=True,
    )


def read(name, pin):
    assert len(pin) == 64
    r = c.read(path(name), pin)
    assert r["stage"] == name and r["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(r["bindings"])
    return r


def money(a, b):
    if not a.get("boards") or not b.get("boards"):
        return None
    q, r = a["boards"][0], b["boards"][0]
    assert q["uuid"] == r["uuid"] and r["millijoules"] >= q["millijoules"]
    return (r["millijoules"] - q["millijoules"]) / 1000


def table(book, h):
    return volume.table(book, book.lookup(h))[0]


def alphabet():
    from radial.stream_folio import Glyph
    from PIL import Image
    from equisymbol.visual_dialogue.visual_order import labels

    tile = Glyph.from_image(Image.new("RGB", (128, 128), "white"))
    terms = list(volume.STAGES)
    values = {}
    for k in terms:
        single = volume.Table("A", (volume.Slot(k, volume.STAGES[k], tile, ()),))
        values[k] = m.key(labels(*single.render())[0])
    assert len(set(values.values())) == m.COUNT
    return values
