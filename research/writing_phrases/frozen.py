"""Require every free image and reading before permitting any ten-way choice."""

from zipfile import ZipFile
from hashlib import sha256
import sys
import numpy as np
from radial.stream_folio import Folio
from . import free as e, study as s
from .free import c, g


def paths():
    return {e.name(split, f) for split in s.SPLITS for f in range(2)}


def contents(folder, files, expected):
    if (
        not folder.is_dir()
        or set(files) != expected
        or {p.name for p in folder.iterdir()} != expected
    ):
        raise ValueError("Incomplete archive")
    for file, pin in files.items():
        c.check(folder / file, pin)


def cascade(pin):
    r, b = s.load("free", pin)
    fit, base, meta, bank, bundle = e.study(r["fit"])
    if not base.items() <= b.items() or r["arms"] != list(e.ARMS):
        raise ValueError("Changed producer")
    contents(e.ROOT, r["files"], paths() | {"ink.zip"})
    return r, b | s.bind(s.D / "frozen.py"), fit, meta, bank, bundle


def read(name):
    with np.load(e.ROOT / name, allow_pickle=False) as book:
        data = dict(book)
    if set(data) != {"marks", "gaps", "pixels", "spelling", "weight"}:
        raise ValueError("Wrong fields")
    return data


def inspect(output, codes, tiles, spelling, pixels, z, seen):
    count = len(codes)
    assert len(codes) == len(pixels) == len(spelling)
    cache = {}
    for indices, given, address in zip(
        codes.tolist(), spelling.tolist(), pixels.tolist(), strict=True
    ):
        key = tuple(indices)
        if key not in cache:
            expected = "".join(output[j] for j in indices)
            packet = Folio(tuple(tiles[j] for j in indices))
            h = address.decode("ascii")
            if h not in seen:
                raw = z.read(h + ".png")
                if c.digest(raw) != h or tuple(Folio.read(raw).cells) != packet.cells:
                    raise ValueError("Different physical answer")
                seen.add(h)
            if c.digest(packet.framed(4)) != h:
                raise ValueError("Altered ink")
            cache[key] = (expected, address)
        if (given, address) != cache[key]:
            raise ValueError("Spelling or picture mismatch")
    return dict(calls=count, distinct=len(cache), holes=int(np.sum(codes == 0)))


def verify(pin):
    release, b, _, _, bank, bundle = cascade(pin)
    seen = set()
    results = {}
    with ZipFile(e.ROOT / "ink.zip") as z:
        for f, face in enumerate(s.FACES):
            output = bundle["alphabet" + str(f)].tolist()
            assert output[0] == ""
            tiles = [e.NONE] + [g.stamp(ch, f) for ch in output[1:]]
            assert len(set(k.digest for k in tiles)) == len(output)
            for split in s.SPLITS:
                name = e.name(split, f)
                n = len(e.field(bank, split)[f])
                obj = read(name)
                a = obj["marks"]
                assert (
                    a.shape == (n, len(e.ARMS), 4)
                    and a.dtype == np.uint16
                    and a.max() < len(tiles)
                )
                assert obj["pixels"].shape == obj["spelling"].shape == a.shape[:2]
                triple = (a.astype(np.int64), obj["gaps"], obj["weight"])
                summary = e.summarize(triple)
                row = release["measured"][name]
                assert summary.items() <= row.items()
                assert (
                    sha256(b"".join(x.tobytes() for x in triple)).hexdigest()
                    == row["before_serialization"]
                )
                results[name] = inspect(
                    output,
                    a.reshape(-1, 4),
                    tiles,
                    obj["spelling"].ravel(),
                    obj["pixels"].ravel(),
                    z,
                    seen,
                )
        if (
            len(seen) != release["members"]
            or len(seen) != len(z.namelist())
            or {h + ".png" for h in seen} != set(z.namelist())
        ):
            raise ValueError("Dangling output")
    assert sum(r["calls"] for r in results.values()) == 50715 * 2 * len(e.ARMS)
    return b, results


def admit(pin):
    r, b = s.load("frozen", pin)
    earlier, base, *other = cascade(r["free"])
    if not base.items() <= b.items() or set(r["results"]) != paths():
        raise ValueError("Unsealed scores")
    return r, b, earlier, *other


def main(pin):
    t = s.begin("frozen")
    b, results = verify(pin)
    c.verify(b)
    s.finish("frozen", t, b, free=pin, results=results)


if __name__ == "__main__":
    main(*sys.argv[1:])
