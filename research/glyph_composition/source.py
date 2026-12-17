"""Restore every training request, its emitted strips and exact visual alternatives."""

from __future__ import annotations
from collections import Counter
import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from safetensors.numpy import load_file

from radial.stream_selection_base import lexicon
from research import stream_reply_illustrations as books
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import ROOT, EVIDENCE, read, sha, write

HOME = ROOT / "glyph-composition"
DATA = HOME / "training"
OUT = EVIDENCE / "glyph-composition"
PLAN = "db93f42fd34c4ffb36a9d4610098c101f975f58fd250e46f0440cc56f5f1675f"
DRAWS = "24c7471e9616291b15c5f912ccb52932de0858ad1e7904a9b07a8bd8887a53ba"
EXTRA = "c7b16f00c76c94bea7192911dde558e6f7f5369099e982c9207491d01715a32b"
NOTE = OUT / "training.json"
CODE = Path("research/glyph_composition")
FILES = (
    "observation.npy",
    "source.bin",
    "events.bin",
    "offsets.npy",
    "starts.bin",
    "palette.npy",
    "pixels.npy",
)


def kernel():
    with TemporaryDirectory() as tmp:
        dst = Path(tmp) / "match.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(CODE / "occurrences.cpp"),
                "-o",
                str(dst),
            ],
            check=True,
        )
        lib = ct.CDLL(str(dst))
    lib.starts.argtypes = [ct.c_void_p] * 4 + [ct.c_int32] * 4 + [ct.c_void_p] * 2 + [ct.c_int32]
    lib.starts.restype = ct.c_int32
    return lib


def match(lib, x, source, y, steps, vocabulary):
    """For each non-stop target store every starting position, including overlaps."""
    if x.ndim != 2 or y.ndim != 3 or y.shape[2] != 4:
        raise ValueError("Expected a rectangular training chunk")
    b, s = x.shape
    t = y.shape[1]
    if (
        len(y) != b
        or source.shape != (b,)
        or steps.shape != (b,)
        or not 1 <= s <= 4096
        or min(t, b, vocabulary) <= 0
        or b * t * s >= 2**30
    ):
        raise ValueError("Training extents disagree")
    arrays = [np.ascontiguousarray(z, dtype="<i4") for z in (x, source, y, steps)]
    record = np.zeros((b, t, 4), dtype="<i4")
    cap = min(b * t * s, 8 * b * t)
    while True:
        matches = np.empty(cap, dtype="<u2")
        found = lib.starts(
            *(item.ctypes.data for item in arrays),
            b,
            s,
            t,
            vocabulary,
            record.ctypes.data,
            matches.ctypes.data,
            cap,
        )
        if found >= 0:
            return record, matches[:found]
        if found != -6 or cap == b * t * s:
            raise ValueError(f"Invalid visual actions ({found})")
        cap = min(cap * 2, b * t * s)


def bind():
    files = [
        CODE / "source.py",
        CODE / "occurrences.cpp",
        OUT / "plan.md",
        books.OUT,
        books.d.TYPED,
        books.teacher.HERE / "extra.safetensors",
        books.HERE / "lengths.npy",
        books.HERE / "atlas.safetensors",
        books.SOURCE,
        Path("models/glyph-stream/tiles/manifest.json"),
        Path("models/glyph-stream/tiles/palette.bin"),
    ]
    links = {str(p): sha(p) for p in files}
    if [links[str(p)] for p in files[2:6]] != [PLAN, DRAWS, books.d.ORIGINAL, EXTRA]:
        raise ValueError("Wrong edition of the training data or plan")
    return links


def verify(pin):
    if not __debug__ or not pin or sha(NOTE) != pin:
        raise ValueError("Provide the external training receipt")
    x = read(NOTE)
    if x["bindings"] != bind() or {f: sha(DATA / f) for f in FILES} != x["files"]:
        raise ValueError("The visual ledger changed")
    return x


def vocabulary(reader, used, folder):
    # Only exact physical identity merges occurrences. A lossy camera collision
    # never merges the underlying pictures. Every observation is already frozen.
    alphabet = lexicon()[1].alphabet.spelling
    ids = np.flatnonzero(used & (reader.vis == 0))
    groups = {}
    representatives = []
    visual = np.zeros(books.d.END, dtype="<i4")
    for symbol in ids:
        tile = alphabet.cell(chr(symbol))
        assert tile.width == tile.height == 32
        rect = tile.rgba
        index = groups.setdefault(rect, len(groups) + 1)
        if index > len(representatives):
            representatives.append(symbol)
        visual[symbol] = index
    ordinary = len(groups)
    del groups
    ink = np.load(books.HOME / "ink.npy", mmap_mode="r", allow_pickle=False)
    assert ink.shape == (55829, 48, 48) and ink.dtype == np.uint8
    # Verify retained picture planes without equating them to ordinary
    # pictures of another size. The model sees observations, never the keys.
    assert len(set(map(bytes, ink))) == len(reader.targets) == len(ink)
    assert np.all(used[reader.targets]) and not visual[reader.targets].any()
    visual[reader.targets] = ordinary + 1 + np.arange(len(ink))
    points = int(visual.max()) + 1
    assert np.array_equal(used, visual > 0)
    atlas = np.zeros((points, 384), dtype=np.float16)
    full = np.zeros(points, dtype=bool)

    def assign(keys, values):
        lookup = visual[keys]
        keep = lookup > 0
        no = lookup[keep]
        values = values[keep]
        assert not full[no].any()
        atlas[no] = values
        full[no] = True
        assert np.array_equal(atlas[no], values)

    for path in (books.d.TYPED, books.teacher.HERE / "extra.safetensors"):
        bank = load_file(path)
        assign(bank["keys"], bank["canonical"])
    obj = load_file(books.HERE / "atlas.safetensors")
    assert np.array_equal(reader.targets, obj["aliases"]) and not len(obj["keys"])
    assign(obj["aliases"], obj["images"])
    assert full[1:].all() and not full[0] and np.isfinite(atlas).all()
    np.save(folder / "observation.npy", atlas, allow_pickle=False)
    count = len(set(map(bytes, atlas[1:])))
    return (
        visual,
        np.asarray([0, *representatives]),
        dict(
            training_text=len(ids),
            printed=ordinary,
            alphabet_collisions=int(len(ids) - ordinary),
            distinct_48px=len(ink),
            total=points - 1,
            feature_collisions=points - 1 - count,
        ),
    )


def counts(out, name, z, events, original):
    length, at, glyph, num = events.T
    p = num > 0
    q = length > 0
    many = length > 1
    assert np.all(p == (at >= 0)) and np.all(q == ((glyph > 0) | many))
    assert np.all(many <= p) and np.all(p <= q)
    row = out.setdefault(name, Counter())
    row.update(
        examples=len(z),
        source=int(z[:, 0].sum()) - 4 * len(z),
        replies=int(z[:, 1].sum()) - len(z),
        events=len(length),
        stops=int((~q).sum()),
        lifted=int(many.sum()),
        repeated_strips=int((many & (num >= 2)).sum()),
        one=int((length == 1).sum()),
        repeated_one=int(((length == 1) & (num >= 2)).sum()),
        required_literals=int((q & ~p).sum()),
        occurrences=int(num.sum()),
        original_draw=int((original == 0).sum()),
        drawable_copy=int(((original == 0) & p).sum()),
        ambiguous_draw=int(((original == 0) & (num >= 2)).sum()),
    )
    assert int(length.sum()) == int(z[:, 1].sum()) - len(z)


def output_targets(reader, rows, prompt, record, offsets, positions, classes):
    # Independent whole UTF-8 expansion, including the image occurrences.
    # Reconstruct every target, using the earliest *physical* occurrence.
    for index, (src, start, hits, width, steps, _) in enumerate(offsets):
        raw, reply = reader.reference(rows[index])
        x = prompt[src : src + width]
        assert np.array_equal(classes[raw[2:-2]], x)
        y = classes[reply[:-1]]
        j = 0
        for span, left, mark, number in record[start : start + steps - 1].tolist():
            if number:
                assert positions[hits] == left
                v = x[left : left + span]
                hits += number
            else:
                assert span == 1 and left == -1 and mark > 0
                v = [mark]
            assert np.array_equal(y[j : j + span], v)
            j += span
        assert j == len(y)
        assert tuple(record[start + steps - 1]) == (0, -1, 0, 0)
        if index + 1 < len(offsets):
            assert hits == offsets[index + 1, 2]
        else:
            assert hits == len(positions)


def encode(folder):
    links = bind()
    edition = books.certify(DRAWS)
    old = edition["tasks"]
    reader, rows, res = books.load()
    sizes = np.load(books.HERE / "lengths.npy", allow_pickle=False).astype("int32")
    audit, totals = reader.pack(rows)
    assert np.array_equal(audit[:, [8, 9, 0]], sizes) and len(rows) == old["n"]
    visible, rep, identities = vocabulary(reader, totals.any(axis=0), folder)
    lib = kernel()
    labels = list(old["groups"])
    offsets = np.zeros((len(rows), 6), dtype="<i8")
    pointer = np.zeros(3, dtype=np.int64)
    kinds = {}
    limit = int(visible.max()) + 1
    with (folder / "source.bin").open("xb") as fs, (folder / "events.bin").open("xb") as fe, (
        folder / "starts.bin"
    ).open("xb") as fu:
        for low in range(0, len(rows), 128):
            ix = slice(low, low + 128)
            z = sizes[ix]
            width, _, t = map(int, z.max(0))
            sequence, program = reader.pack(rows[ix], width, t)
            a, b = z[:, 0], z[:, 2]
            assert np.all(sequence[:, :2] == [books.d.END + 1, books.d.END + 2])
            assert np.all(
                sequence[np.arange(len(z))[:, None], a[:, None] + [-2, -1]]
                == [books.d.END, books.d.END + 3]
            )
            n = a - 4
            source = sequence[:, 2 : width - 2]
            valid = np.arange(width - 4) < n[:, None]
            x = visible[np.where(valid, source, 0)]
            ordinary = program[:, :, 0] == 0
            program[:, :, 1][ordinary] = visible[program[:, :, 1][ordinary]]
            lift = program[:, :, 0] == 1
            program[:, :, 2:][lift] -= 2
            events, positions = match(lib, x, n, program, b, limit)
            amount = events[:, :, 3].sum(axis=1)
            delta = np.stack((n, b, amount), axis=1)
            offsets[ix, :3] = pointer + np.cumsum(delta, axis=0) - delta
            offsets[ix, 3:] = np.stack((n, b, res["task"][ix]), axis=1)
            pointer += delta.sum(axis=0)
            active = np.arange(t) < b[:, None]
            x[valid].tofile(fs)
            events[active].tofile(fe)
            positions.tofile(fu)
            for group in np.unique(res["task"][ix]):
                chosen = res["task"][ix] == group
                mask = active & chosen[:, None]
                counts(kinds, labels[group], z[chosen], events[mask], program[:, :, 0][mask])
    np.save(folder / "offsets.npy", offsets, allow_pickle=False)
    for name, values in kinds.items():
        assert values["examples"] == old["groups"][name]["n"] == values["stops"]
    obs = sum(kinds.values(), Counter())
    flat = np.memmap(folder / "source.bin", dtype="<i4", mode="r")
    actions = np.memmap(folder / "events.bin", dtype="<i4", mode="r").reshape(-1, 4)
    indices = np.memmap(folder / "starts.bin", dtype="<u2", mode="r")
    assert list(map(int, pointer)) == [len(flat), len(actions), len(indices)]
    assert obs["events"] == old["steps"] and obs["replies"] == old["targets"] - len(rows)
    print("restored", len(flat), len(actions), len(indices), flush=True)
    output_targets(reader, rows, flat, actions, offsets, indices, visible)
    # A literal is admitted only if at least one training reply needs it.
    basis = set(actions[(actions[:, 0] == 1) & (actions[:, 1] < 0), 2].tolist())
    assert min(basis) > 0 and max(basis) < len(rep)
    palette = lexicon()[1].alphabet.spelling
    tiles = sorted(
        [(palette.cell(chr(rep[j])).anonymous(), j) for j in basis], key=lambda z: z[0].digest
    )
    raster = np.stack([tile.pixels()[:, :, 0] for tile, _ in tiles])
    assert all(
        bytes(np.dstack([r, r, r, np.full_like(r, 255)])) == tile.rgba
        for (tile, _), r in zip(tiles, raster, strict=True)
    )
    np.save(folder / "pixels.npy", raster, allow_pickle=False)
    palette_ids = np.array([int(j) for _, j in tiles], dtype="<i4")
    np.save(folder / "palette.npy", palette_ids, allow_pickle=False)
    both = int((np.isin(actions[:, 2], palette_ids) & (actions[:, 3] > 0)).sum())
    assert both + obs["required_literals"] == int(np.isin(actions[:, 2], palette_ids).sum())
    return dict(
        bindings=links,
        instructions=dict(
            fields=["width", "first", "singleton", "matches"],
            offsets=["source", "event", "positions", "source_length", "steps", "group"],
            order=labels,
        ),
        groups=kinds,
        all=obs,
        pictures=identities,
        palette=dict(
            size=len(tiles), overlapping_copy=both, ord_sha256=sha256(bytes(raster)).hexdigest()
        ),
        limits=dict(
            source=int(offsets[:, 3].max()),
            steps=int(offsets[:, 4].max()),
            target=int(sizes[:, 1].max() - 1),
            span=int(actions[:, 0].max()),
            occurrences=int(actions[:, 3].max()),
        ),
        files={f: sha(folder / f) for f in FILES},
        asset_bytes=sum((folder / f).stat().st_size for f in FILES),
    )


def main():
    t = perf_counter()
    owner = cpu()
    if not __debug__ or sys.byteorder != "little" or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Require a pinned checked run")
    if DATA.exists() or NOTE.exists():
        raise FileExistsError("Keep earlier data")
    HOME.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=HOME) as temp:
        dest = Path(temp) / "training"
        dest.mkdir(mode=0o700)
        record = encode(dest)
        dest.rename(DATA)
    record["resources"] = receipt(owner, t)
    write(NOTE, record)
    print("census", record["all"], record["palette"], record["limits"], sha(NOTE), flush=True)


if __name__ == "__main__":
    main()
