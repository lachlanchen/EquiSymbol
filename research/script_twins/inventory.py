"""Fix the printed alphabet from the original trial and two single-character tables."""

from pathlib import Path

from equisymbol import visual_grid as g
from equisymbol.script_twins.addresses import assign, table
from radial.ilm.tokens import lexicon
from .study import old, c

TS = "6b5a0a799bea2bb22c001f635eaa3fc2904310f0c08addbff275477a80ecf09a"
ST = "9207708da9f2e2a248f39c457b2fccad26ec42e7efaf47a860e6900464f4cac5"
BASIC = "08d80b539ecbcb14592e81171ad820d89bd87b378a4ecaea3a283a6549b6815f"
FILES = [
    "equisymbol/script_twins/addresses.py",
    "equisymbol/visual_grid.py",
    "radial/ilm/tokens.py",
    *old.TILES,
]


def maps():
    import opencc

    src = Path(opencc.__file__).parent / "dictionary"
    return [
        table(c.check(src / name, pin).read_text(encoding="utf-8"))
        for name, pin in (("TSCharacters.txt", TS), ("STCharacters.txt", ST))
    ]


def build():
    v = g.Grid.load(old.W / "grid.json", BASIC)
    codec = lexicon()
    ts, st = maps()
    fill = codec.alphabet.spelling
    available = {
        x
        for x in fill.tiles.table
        if x is not None
        and (x in ts or x in v.codes)
        and codec.known(fill.cell(x)) == x
    }
    by_key = {g.key(fill.cell(x)): x for x in available}
    assert len(available) == len(by_key) and v.codes.keys() <= available
    return assign(v, available, ts, st)


def validate(doc):
    x = build()
    assert x.aliases == doc["aliases"] and x.new == doc["new"]
    return x
