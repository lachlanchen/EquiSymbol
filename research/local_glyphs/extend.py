"""Check distinct pixel material with the original reservation unchanged."""

import sys
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from . import census as r
from . import study as s
from .study import c

CENSUS = "25294041691416267bb79000478eddde2d321dddfdbe527f567eda890ef6db3b"


def files():
    groups = (
        "local-illustrations/examples/*/*/answer.eqg",
        "read-history/examples/*/local/text/answer.eqg",
        "point-and-read/examples/*/original/answer.eqg",
    )
    return r.assets() + [p for g in groups for p in sorted(c.BASE.glob(g))]


def replay(signs):
    code = lexicon()
    inventory = {}
    drawings = []
    for x in signs:
        original = s.Path(x["file"])
        if original not in inventory:
            out = Carrier.receive(code, original.read_bytes())
            assert out.corrections == 0
            inventory[original] = out
        mark = inventory[original].ink.cells[x["cell"]]
        assert mark.digest == x["pixels"] and code.known(mark) is None
        assert not any(mark == prev for prev in drawings)
        drawings.append(mark)
    return tuple(drawings)


def main(pin):
    assert pin == CENSUS
    new = files()
    t, b = s.begin(
        "extension",
        s.R / "extend.py",
        s.R / "census.py",
        s.path("census"),
        s.A / "more.md",
        "radial/stream_exchange.py",
        "radial/stream_folio.py",
        "equisymbol/visible_reply.py",
        *new,
    )
    source = s.read("census", pin)
    first = c.read(s.file(source, r.HAND))
    all_signs = r.roster(new)
    assert all_signs[: len(first)] == first and first == r.roster(r.assets())
    seen = replay(all_signs)
    check = r.gate(source["result"], len(seen))
    print(check, len(seen), flush=True)
    s.finish(
        "extension",
        t,
        b,
        original=len(first),
        census=pin,
        shapes=len(seen),
        roster=all_signs,
        check=check,
        qualified=all(check.values()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
