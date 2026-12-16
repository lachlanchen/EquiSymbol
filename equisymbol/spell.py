"""Read committed stamp bytes. No hidden state, question, translator or answer key."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from hashlib import sha256
import argparse
import json
import struct

from radial.stream_selection_base import ROOT

PINS = {
    "pen/paint.u8": "36cccd2e0a7c58ea46e0a95aed85dad094b8a154a1ea6732b8026115509189bb",
    "pen/unambiguous.i32": "54dda71bb430e8b860558e00f0adf7ab6f62d3b97ba5d76f03668acf5a502979",
    "lessons/aliases.json": "2717318cb79673ca65d70822cc99598867a3d912e60f5b92e011d9dcea113e97",
    "spell/readings.bin": "50f58efbc10407e4c0d9d349b21465f9816a26ef52123e98dee9317461d16185",
}
MODES = ("compatible", "learned", "unique")


@dataclass(frozen=True)
class Reading:
    """The possible printed names, optional hypothesis, and its round-trip status."""

    candidates: tuple[str, ...]
    learned: str | None
    compatible: str | None
    origin: str

    @property
    def unique(self):
        return self.candidates[0] if len(self.candidates) == 1 else None

    def choose(self, mode):
        if mode not in MODES:
            raise ValueError("Unknown spelling policy")
        return getattr(self, mode)


UNKNOWN = Reading((), None, None, "unknown")
COPY = Reading((), None, None, "copy")


@dataclass(frozen=True)
class Strip:
    cells: tuple[Reading, ...]

    def text(self, mode="compatible", missing="\ufffc"):
        if mode not in MODES:
            raise ValueError("Unknown spelling policy")
        return "".join(x.choose(mode) or missing for x in self.cells)

    def report(self, mode):
        return dict(
            policy=mode,
            text=self.text(mode),
            cells=[
                dict(
                    origin=r.origin,
                    possible=r.candidates,
                    name=r.choose(mode),
                    unique=r.unique,
                    predicted=r.learned,
                    matches=(r.learned in r.candidates if r.learned is not None else None),
                )
                for r in self.cells
            ],
        )


def _get(key):
    raw = (ROOT / "models" / "glyph-stream" / key).read_bytes()
    if sha256(raw).hexdigest() != PINS[key]:
        raise ValueError("Changed spelling asset " + key)
    return raw


def _unpack(bank, labels, groups, exceptions):
    singles = tuple(x[0] for x in struct.iter_unpack("<i", labels))
    choices = dict(json.loads(groups))
    corrections = {k: (a, b) for k, a, b in struct.iter_unpack("<HII", exceptions)}
    keys = {j for j, x in enumerate(singles) if x < 0}
    if (
        set(choices) != keys
        or not keys <= corrections.keys()
        or len(bank) != len(singles) * 256
        or len(corrections) * 10 != len(exceptions)
    ):
        raise ValueError("Incomplete drawing alphabet or corrections")
    lookup = {}
    for j, code in enumerate(singles):
        names = (code,) if code >= 0 else tuple(choices[j])
        a, b = corrections.pop(j, (code, code))
        if b not in names or any(n < 0 or 0xD800 <= n <= 0xDFFF or n > 0x10FFFF for n in (a, b, *names)):
            raise ValueError("Invalid Unicode candidates")
        lookup[bank[256 * j : 256 * j + 256]] = Reading(tuple(map(chr, names)), chr(a), chr(b), "draw")
    if corrections or len(lookup) != len(singles):
        raise ValueError("Duplicate stamps or spurious correction")
    return lookup


class Speller:
    """Map 256 unsigned black-ink values to a hypothesis and its print alternatives."""

    def __init__(self):
        self._by_ink = _unpack(*(_get(k) for k in PINS))

    def stamp(self, ink):
        if not isinstance(ink, bytes) or len(ink) != 256:
            raise ValueError("Require a 16 by 16 unsigned ink drawing")
        return self._by_ink.get(ink, UNKNOWN)

    def read(self, history, *, copies=True):
        """Read a saved History or actual Reply, preserving every original source picture."""
        from .continuation import History, _width
        from radial.stream_written_page import read_bytes
        from radial.ilm.tokens import lexicon

        if not isinstance(history, History):
            history = History.from_reply(history)
        out = []
        for ev in history.events:
            for _ in range(_width(ev)):
                cell = history.visual.cells[len(out)]
                if ev == "stamp":
                    out.append(self.stamp(read_bytes(cell)))
                else:
                    name = lexicon().known(cell) if copies else None
                    out.append(COPY if name is None else Reading((name,), name, name, "copy"))
        return Strip(tuple(out))


@lru_cache(maxsize=1)
def speller():
    return Speller()


def main(argv=None):
    from .continuation import History

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("history", type=Path)
    p.add_argument("--mode", choices=MODES, default="compatible")
    p.add_argument(
        "--no-copies", action="store_true", help="Leave all lifted originals without a spelling"
    )
    p.add_argument("--text", action="store_true", help="Print a plain Unicode rendering")
    args = p.parse_args(argv)
    view = speller().read(History.load(args.history), copies=not args.no_copies)
    print(view.text(args.mode) if args.text else json.dumps(view.report(args.mode), ensure_ascii=False))


if __name__ == "__main__":
    main()
