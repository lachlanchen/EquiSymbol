"""Convert the same original 1,643 detector outputs to ordinary mark packets."""

from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo

import numpy as np
from equisymbol.visual_dialogue import fragment_page as f, ink
from research.positioned import source
from research.visual_dialogue import common as c
from . import study as s


def counts(piece, location, image):
    # Independent support check. Nonwhite samples have exactly one owner
    # outside the words. In an overlap, compare each word in its entirety.
    a = np.asarray(image)
    mask = np.zeros(a.shape[:2], dtype=np.bool_)
    assert piece.places == location.places and piece.size == image.size
    for g, p in zip(piece.marks[: piece.count], piece.places, strict=True):
        x, y, r, b = p.box
        assert np.array_equal(a[y:b, x:r], g.pixels()[:, :, :3])
        mask[y:b, x:r] = True
    rest = a.copy()
    rest[mask] = 255
    boxes = []
    for g, (x, y) in zip(piece.marks[piece.count :], piece.fragments, strict=True):
        r, b = x + g.width, y + g.height
        q = rest[y:b, x:r]
        assert np.array_equal(q, g.pixels()[:, :, :3])
        assert all((edge != 255).any() for edge in (q[0], q[-1], q[:, 0], q[:, -1]))
        boxes.append((x, y, r, b))
        q[:] = 255
    assert (rest == 255).all()
    measured = sum(16 + 4 * (r - x) * (b - y) for x, y, r, b in boxes)
    groups = defaultdict(list)
    for x, y, r, b in boxes:
        assert x // 32 == (r - 1) // 32 and y // 32 == (b - 1) // 32
        groups[x // 32, y // 32].append((x, y, r, b))
    base = 0
    for cells in groups.values():
        x, y, r, b = zip(*cells)
        base += 16 + 4 * (max(r) - min(x)) * (max(b) - min(y))
    assert measured <= base
    for key, values in (("words", mask), ("remainder", ~mask)):
        assert np.array_equal(np.where(values[:, :, None], a, 255), piece.render(key))
    assert piece.render().tobytes() == image.tobytes()
    return dict(
        words=piece.count,
        empty=int(not piece.count),
        fragments=len(boxes),
        unsplit=len(groups),
        charge=measured,
        base=base,
        pixels=mask.size,
        word_area=int(mask.sum()),
    )


def readpack(z, h):
    head = z.read(h + "/page.bin")
    _, entries, _ = f.parse(head)
    data = {"page.bin": head}
    for i in range(len(entries)):
        k = f.chunk_name(i)
        data[k] = z.read(h + "/" + k)
    return f.Stream.unpack(data)


def totals(rows):
    count = defaultdict(Counter)
    for item in rows:
        for tag in ("all", *item["roles"]):
            count[tag].update(item["numbers"])
    return dict(count)


def release(pin):
    rec = s.read("pack", pin)
    index = list(c.consume(s.FOLDER / "index.jsonl.gz", rec["rows"]))
    assert len(index) == len(set(x["rgb"] for x in index)) == 1643
    assert totals(index) == rec["counts"]
    return rec, index, c.check(s.FOLDER / "packets.zip", rec["archive"])


def run(pin):
    t = s.begin("pack")
    meta, rows, original = source.release(pin)
    assert meta["panel"] == s.PANEL
    enroll = c.roster(s.PANEL)
    types = source.census(enroll)
    archive = c.frames(s.PANEL)
    bindings = s.bind(s.R / "pack.py") | {str(source.E / "streams.json"): pin}
    assert [r["source"] for r in rows] == list(types)
    if s.FOLDER.exists():
        raise FileExistsError(s.FOLDER)
    index = []
    with TemporaryDirectory(dir=s.W) as work:
        out = Path(work) / "pictures"
        out.mkdir()
        with ZipFile(original) as inputs, ZipFile(out / "packets.zip", "w") as z:
            for row in rows:
                h = row["source"]
                page = source.recover(inputs, h)
                start = perf_counter()
                stream = f.Stream.extract(page)
                mid = perf_counter()
                items = stream.pack()
                elapsed = perf_counter()
                for k, block in items.items():
                    z.writestr(ZipInfo(h + "/" + k), block)
                size = sum(map(len, items.values()))
                index.append(
                    dict(
                        rgb=h,
                        roles=types[h],
                        numbers=dict(
                            images=1,
                            bytes=size,
                            original_bytes=row["input_bytes"],
                            positioned_bytes=row["packed_bytes"],
                            packets=len(items) - 1,
                            crop_seconds=mid - start,
                            write_seconds=elapsed - mid,
                        ),
                    )
                )
                if len(index) % 64 == 0:
                    print("pack", len(index), round(c.cost(t)["wall_s"], 1), flush=True)
        with ZipFile(archive) as images, ZipFile(original) as inputs, ZipFile(
            out / "packets.zip"
        ) as z:
            assert (
                len(z.namelist())
                == len(set(z.namelist()))
                == sum(i["numbers"]["packets"] + 1 for i in index)
            )
            for j, item in enumerate(index, 1):
                h = item["rgb"]
                pic = ink.photo(images.read(h + ".png"))
                assert ink.visual_hash(pic) == h
                start = perf_counter()
                decoded = readpack(z, h)
                item["numbers"]["decode_seconds"] = perf_counter() - start
                item["numbers"].update(counts(decoded, source.recover(inputs, h), pic))
                assert decoded.render("strip").mode == "RGB"
                if j % 64 == 0:
                    print("verify", j, round(c.cost(t)["wall_s"], 1), flush=True)
        c.rows(out / "index.jsonl.gz", index)
        out.rename(s.FOLDER)
    s.publish(
        "pack",
        t,
        bindings,
        source=pin,
        panel=s.PANEL,
        counts=totals(index),
        rows=c.sha(s.FOLDER / "index.jsonl.gz"),
        archive=c.sha(s.FOLDER / "packets.zip"),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
