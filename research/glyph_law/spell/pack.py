"""Compute the ordinal of one section of the supported print map."""

from time import perf_counter
from pathlib import Path
from collections import Counter
import json
import sys

from equisymbol import spell
from research.glyph_law.spell import verify, compile as maker
from research.stream_legend import read, sha, write

ROOT = maker.PUBLIC / "printable"
SPEC = "b48ac091de7948bb9b57c3cb83c962e4fb1585a81e0c2b41540ea168b9fb457d"
OUT = ROOT / "encoded.json"
BINARY = Path("models/glyph-stream/spell/compatible.u8")


def require(pin):
    if not __debug__ or not pin or sha(verify.DEST) != pin or sha(ROOT / "protocol.md") != SPEC:
        raise ValueError("Unexpected source or verification")
    replay = read(verify.DEST)
    assert sha(spell.__file__) == replay["speller"] and sha(verify.__file__) == replay["code"]
    assert replay["counts"]["compatible_changes"] == 0
    verify.load(replay["compiled"])


def main(pin):
    started = perf_counter()
    cg = maker.data.bounds(8, False)
    require(pin)
    if OUT.exists() or BINARY.exists():
        raise FileExistsError(BINARY)
    blocks = sorted(json.loads(spell._get("lessons/aliases.json")))
    ink = spell._get("pen/paint.u8")
    labels = spell.Speller()
    k = 0
    span = 1
    sizes = Counter()
    for j, codes in blocks:
        g = labels.stamp(ink[256 * j : 256 * (j + 1)])
        k += span * codes.index(ord(g.compatible))
        sizes[len(codes)] += 1
        span *= len(codes)
    bits = (span - 1).bit_length()
    assert sizes == {2: 207, 3: 6, 4: 1} and bits == 219
    assert 0 <= k < span
    packed = k.to_bytes((bits + 7) // 8, "little")
    with BINARY.open("xb") as f:
        f.write(packed)
    cost = maker.data.receipt(cg, started)
    assert cost["seconds"] < 2700 and cost["swap_bytes"] == 0
    write(
        OUT,
        dict(
            code=sha(__file__),
            source=pin,
            protocol=SPEC,
            counts=sizes,
            choices=str(span),
            bits=bits,
            bytes=len(packed),
            data=sha(BINARY),
            cost=cost,
        ),
    )
    print("terminal", sha(OUT), len(packed), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
