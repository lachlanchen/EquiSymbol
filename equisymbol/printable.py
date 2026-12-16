"""A compact post-generation reader with one printable choice for each collision."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import argparse
import json
import math
import struct

from .spell import ROOT, Reading, Speller, _get


CHOICES = Path("models/glyph-stream/spell/compatible.u8")
PIN = "73d55d554c339df3c2fc823e48209e8e2d4fe67b1ca66b01fcd1b0ec0e42b790"


def size(radices):
    if any(not isinstance(m, int) or isinstance(m, bool) or m < 2 for m in radices):
        raise ValueError("Each ambiguous spelling requires at least two candidates")
    return ((math.prod(radices) - 1).bit_length() + 7) // 8


def encode(radices, digits):
    """A least-significant digit belongs to the lowest address."""
    length = size(radices)
    code = 0
    for m, d in zip(reversed(radices), reversed(digits), strict=True):
        if not isinstance(d, int) or isinstance(d, bool) or not 0 <= d < m:
            raise ValueError("Digit outside the alias list")
        code = code * m + d
    return code.to_bytes(length, "little")


def decode(radices, data):
    if not isinstance(data, bytes) or len(data) != size(radices):
        raise ValueError("Incorrect length for the alias stream")
    value = int.from_bytes(data, "little")
    out = []
    for m in radices:
        value, d = divmod(value, m)
        out.append(d)
    if value:
        raise ValueError("Unused spelling code")
    return tuple(out)


def alternatives():
    groups = json.loads(_get("lessons/aliases.json"))
    return {address: tuple(map(chr, items)) for address, items in sorted(groups)}


class Printable(Speller):
    """Only printable candidates. No call to the free spelling model or its compiled map."""

    def __init__(self):
        data = (ROOT / CHOICES).read_bytes()
        if sha256(data).hexdigest() != PIN:
            raise ValueError("Unexpected spelling code")
        groups = alternatives()
        widths = tuple(map(len, groups.values()))
        digits = dict(zip(groups, decode(widths, data), strict=True))
        ink = _get("pen/paint.u8")
        scalar = struct.iter_unpack("<i", _get("pen/unambiguous.i32"))
        table = {}
        for j, (code,) in enumerate(scalar):
            letters = (chr(code),) if code >= 0 else groups[j]
            chosen = letters[0 if code >= 0 else digits.pop(j)]
            table[ink[256 * j : 256 * (j + 1)]] = Reading(letters, None, chosen, "draw")
        if len(table) * 256 != len(ink) or digits:
            raise ValueError("Incomplete spelling table")
        self._by_ink = table


@lru_cache(maxsize=1)
def printable():
    return Printable()


def main(argv=None):
    from .continuation import History

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("history", type=Path)
    p.add_argument("--no-copies", action="store_true")
    p.add_argument("--text", action="store_true")
    args = p.parse_args(argv)
    view = printable().read(History.load(args.history), copies=not args.no_copies)
    if args.text:
        print(view.text())
    else:
        print(
            json.dumps(
                dict(
                    text=view.text(),
                    cells=[
                        dict(
                            possible=r.candidates,
                            display=r.compatible,
                            origin=r.origin,
                            ambiguous=len(r.candidates) > 1,
                        )
                        for r in view.cells
                    ],
                ),
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
