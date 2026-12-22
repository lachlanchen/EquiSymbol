"""Independent physical read-back is required before opening multiple choice."""

from __future__ import annotations
from zipfile import ZipFile
import sys
import numpy as np
from research.writing_phrases import frozen as past
from . import free as e, study as s
from .free import prior


def read(name):
    with np.load(e.ROOT / name, allow_pickle=False) as sheet:
        return dict(sheet)


def chain(pin):
    r, b = s.read("free", pin)
    other, paths, bank, bundle = e.source(r["fit"])
    if (
        not other.items() <= b.items()
        or r["arms"] != list(e.ARMS)
        or r["diagnostics"] != list(e.MEASURES)
    ):
        raise ValueError("Wrong free output")
    past.contents(e.ROOT, r["files"], past.paths() | {"ink.zip"})
    return (
        r,
        b | s.bind(s.R / "frozen.py", s.previous.D / "frozen.py"),
        paths,
        bank,
        bundle,
    )


def check(pin, archive):
    if archive != s.FORMER_FREE_SEAL:
        raise ValueError("Wrong control")
    r, b, _, bank, bundle = chain(pin)
    earlier, old, raw, *_ = past.admit(archive)
    if earlier["free"] != s.FORMER_FREE or raw["fit"] != s.BEFORE:
        raise ValueError("Old weights changed")
    b |= old
    seen = set()
    metrics = {}
    with ZipFile(e.ROOT / "ink.zip") as z:
        for f in range(2):
            letters = bundle["alphabet" + str(f)].tolist()
            tiles = [prior.NONE] + [prior.g.stamp(ch, f) for ch in letters[1:]]
            assert len(tiles) == len({t.digest for t in tiles})
            for split in s.SPLITS:
                name = prior.name(split, f)
                n = len(prior.field(bank, split)[f])
                rows = read(name)
                for i, key in enumerate(("updated", "old")):
                    assert r["measurements"][name][key] == e.verify(
                        rows["diagnostic"][:, i]
                    )
                a = rows["marks"]
                assert a.shape == (n, len(e.ARMS), 4) and a.max() < len(letters)
                oldrows = past.read(name)
                newidx = e.ARMS.index("base")
                oldidx = prior.ARMS.index("binding")
                for k in ("marks", "spelling", "pixels"):
                    if not np.array_equal(rows[k][:, newidx], oldrows[k][:, oldidx]):
                        raise ValueError("Original reader mismatch: " + k)
                metrics[name] = past.inspect(
                    letters,
                    a.reshape(-1, 4),
                    tiles,
                    rows["spelling"].ravel(),
                    rows["pixels"].ravel(),
                    z,
                    seen,
                ) | dict(base_same=n)
                print(name, metrics[name], flush=True)
        if (
            len(seen) != r["members"]
            or len(seen) != len(z.namelist())
            or {h + ".png" for h in seen} != set(z.namelist())
        ):
            raise ValueError("Unaccounted file")
    assert sum(m["calls"] for m in metrics.values()) == 2 * 50715 * len(e.ARMS)
    return b, metrics


def admit(pin):
    r, b = s.read("frozen", pin)
    _, expected, *pack = chain(r["free"])
    if (
        not expected.items() <= b.items()
        or r["prior"] != s.FORMER_FREE_SEAL
        or set(r["panels"]) != past.paths()
    ):
        raise ValueError("Incomplete verification")
    return b, *pack


def main(pin, archive):
    t = s.begin("frozen")
    b, metrics = check(pin, archive)
    s.save("frozen", t, b, free=pin, prior=archive, panels=metrics)


if __name__ == "__main__":
    main(*sys.argv[1:])
