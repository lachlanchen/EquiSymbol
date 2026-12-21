"""Read training photographs once. No free answer or linguistic supervision."""

from zipfile import ZipFile
import sys
import numpy as np

from equisymbol.visual_dialogue import answer_region as r, ink
from research.visual_dialogue import common as c
from research.ink_prediction import study as prior
from . import writer, source, study as s, fetch

BLOCK = 128


def signature(row):
    return {k: row[k] for k in ("ordinal", "grid", "print", "rgb")}


def pack(x, y):
    n = y.size
    if (
        x.shape != (2, n, r.HEADS)
        or x.dtype != np.float16
        or not np.isfinite(x).all()
        or not 0 < n <= r.BUDGET
    ):
        raise ValueError("Invalid optical recording")
    if y.ndim != 2 or not np.isfinite(y).all() or np.any(y < 0) or np.any(y > 1):
        raise ValueError("Invalid fractions")
    return x.astype("<f2", copy=False).tobytes() + y.astype("<f8", copy=False).tobytes()


def decode(blob, grid):
    h, w = grid
    n = h * w
    if len(blob) != n * (4 * r.HEADS + 8):
        raise ValueError("Invalid recording length")
    return (
        np.frombuffer(blob, "<f2", count=2 * n * r.HEADS).reshape(2, n, r.HEADS),
        np.frombuffer(blob, "<f8", offset=4 * n * r.HEADS).reshape(h, w),
    )


def name(offset):
    return f"training-{offset:05d}.bin"


def entry(reader, z, masks, row):
    photo = source.photo(z, row)
    question = source.question(row["question"])
    if ink.visual_hash(question.picture()) != row["print"]:
        raise ValueError("Changed question image")
    req = r.request(reader.proc, photo, question)
    if len(req.planes) != 2:
        raise ValueError("Unpictured question")
    _, x, hw = r.scan(reader.net, req, answer=False)
    if list(hw) != row["grid"]:
        raise ValueError("Site mismatch")
    binary = source.training_mask(masks, row)
    y = r.occupancy(binary, hw)
    blob = pack(x, y)
    return blob, dict(
        **signature(row),
        raw=c.digest(blob),
        bytes=len(blob),
        tokens=len(req.ids),
        after_sites=req.planes[1].length,
        area=int(binary.sum()),
    )


def batch(reader, z, masks, subset, start, bindings, stamp):
    f = s.W / name(start)
    side = f.with_suffix(".json")
    identity = dict(
        start=start,
        rows=len(subset),
        roster=c.digest(c.orjson.dumps([signature(x) for x in subset])),
        owner=stamp,
        code=c.digest(c.orjson.dumps(bindings, option=c.orjson.OPT_SORT_KEYS)),
    )
    if side.exists():
        prev = c.read(side)
        if prev["identity"] != identity:
            raise ValueError("Different saved inputs")
        c.check(f, prev["data"])
        return prev
    rows = []

    def write(fd):
        for x in subset:
            blob, rec = entry(reader, z, masks, x)
            if fd.write(blob) != len(blob):
                raise IOError("Short recording")
            rows.append(rec)

    digest = c.install(f, write)
    rec = dict(identity=identity, data=digest, observations=rows)
    c.save(side, rec)
    return rec


class Examples:
    def __init__(self, rows, receipt):
        self.rows, self.receipt = rows, receipt

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        seen = 0
        for first in range(0, len(self), BLOCK):
            file = s.W / name(first)
            side = file.with_suffix(".json")
            files = self.receipt["files"]
            meta = c.read(side, files[side.name])
            take = self.rows[first : first + BLOCK]
            if (
                meta["data"] != files[file.name]
                or meta["identity"]["start"] != first
                or meta["identity"]["rows"] != len(take)
                or len(meta["observations"]) != len(take)
            ):
                raise ValueError("Incorrect training block")
            with c.check(file, meta["data"]).open("rb") as fd:
                for address, line in zip(take, meta["observations"], strict=True):
                    if signature(line) != signature(address):
                        raise ValueError("Training pixels changed")
                    blob = fd.read(line["bytes"])
                    if c.digest(blob) != line["raw"]:
                        raise ValueError("Recording mismatch")
                    seen += 1
                    yield decode(blob, line["grid"])
                if fd.read(1):
                    raise ValueError("Extra training records")
        if seen != len(self):
            raise ValueError("Missing training recordings")


def main(source_pin, ink_pin):
    start = s.start("record", gpu=True)
    original, rows, _ = source.sources(source_pin)
    source.edition(original["edition"], ["train", "masks"])
    bindings = s.bind(
        "record",
        s.path("source"),
        s.R / "source.py",
        prior.path("fit-ink"),
        s.R / "writer.py",
        *s.NET,
    )
    used = []
    allfiles = {}
    meta = {}
    with writer.opened(meta, ink_pin) as net, ZipFile(
        fetch.archive("train")
    ) as z, ZipFile(fetch.archive("masks")) as masks:
        for i in range(0, len(rows), BLOCK):
            f = s.W / name(i)
            side = f.with_suffix(".json")
            item = batch(
                net,
                z,
                masks,
                rows[i : i + BLOCK],
                i,
                bindings,
                dict(inputs=source_pin, ink=ink_pin),
            )
            used.extend(item["observations"])
            allfiles[f.name] = item["data"]
            allfiles[side.name] = c.sha(side)
            print("recorded", len(used), round(c.cost(start)["wall_s"], 2), flush=True)
    if [signature(x) for x in used] != [signature(x) for x in rows]:
        raise RuntimeError("Training roster mismatch")
    s.release(
        "record",
        start,
        bindings,
        source=source_pin,
        ink=ink_pin,
        gpu=meta,
        files=allfiles,
        train=len(rows),
        sites=sum(a * b for a, b in (x["grid"] for x in used)),
        max_prompt=max(x["tokens"] for x in used),
        photographs=sum(x["area"] > 0 for x in used),
        bytes=sum(x["bytes"] for x in used),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
