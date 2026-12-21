"""Make fields, optical options and source overlap flags before any evaluation."""

from __future__ import annotations
from collections import Counter
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import cv2
import numpy as np
import orjson

from equisymbol.visual_dialogue import gap_decision as g
from . import study as s
from .source import c, MASK, packet

FIELDS = s.W / "material"
FACES = ("sans", "serif")
EXPECTED = {"dev": (3218, 23011), "out": (3754, 27704)}
CORPORA = ("wikipedia-zh", "minimind")


def sources(split):
    packet(split)
    with (s.W / (split + ".txt")).open("rb") as f:
        for line in f:
            q = orjson.loads(line)
            if (
                set(q) != {"content", "candidates"}
                or len(q["candidates"]) != 10
                or any(len(z) != 4 or not isinstance(z, str) for z in q["candidates"])
            ):
                raise ValueError("Unexpected publisher format")
            yield q


def blanks(line):
    """Preserve the printed positions in one paragraph. Other masks each use four sites."""
    cells = []
    pending = []
    cursor = 0
    for m in MASK.finditer(line):
        cells.extend(line[cursor : m.start()])
        cursor = m.end()
        pending.append((m.group(), len(cells)))
        cells.extend([None] * 4)
    cells.extend(line[cursor:])
    for key, j in pending:
        left = cells[max(j - 30, 0) : j]
        r = cells[j + 4 : j + 34]
        yield (
            key,
            [""] * (30 - len(left)) + left + [None] * 4 + r + [""] * (30 - len(r)),
        )


class Reader:
    def __init__(self, palette):
        self.palette = palette

    @lru_cache(maxsize=None)
    def code(self, ch, face):
        if ch is None:
            return 0
        if ch == "":
            return s.V
        try:
            ink = g.stamp(ch, face)
        except ValueError:
            return -1
        i = self.palette.read(ink, face)
        if i != self.palette.ids.get(ch, 0):
            # Exact physical aliases can carry identical readings. They must
            # agree in ink; never use their textual names to disambiguate them.
            if not i or ink != self.palette.letter(i, face):
                raise ValueError("Inconsistent alphabet")
        return i


def encode(split, reader):
    output = Counter()
    ids = []
    held = []
    opts = []
    marks = []
    counts = []
    for group in sources(split):
        phrases = group["candidates"]
        output["repeated_text_groups"] += int(len(set(phrases)) < 10)
        opts.append(
            [
                [[reader.code(ch, f) for ch in word] for word in phrases]
                for f in range(2)
            ]
        )
        marks.append(phrases)
        n = len(ids)
        for text in group["content"]:
            for k, cells in blanks(text):
                ids.append(k)
                output["neighbour_mask_positions"] += cells.count(None) - 4
                held.append([[reader.code(ch, f) for ch in cells] for f in range(2)])
        counts.append(len(ids) - n)
    if (
        len(set(ids)) != len(ids)
        or (len(counts), len(ids)) != EXPECTED[split]
        or min(counts) < 1
        or max(counts) > 10
    ):
        raise ValueError("Publisher identity mismatch")
    xx = np.asarray(held, dtype=np.int16).transpose(1, 0, 2)
    yy = np.asarray(opts, dtype=np.int16).transpose(1, 0, 2, 3)
    output["absent_picture_in_fields"] = int((xx < 0).sum())
    output["absent_picture_in_choices"] = int((yy < 0).sum())
    if (yy < 0).any():
        raise ValueError("Physical candidate required")
    result = dict(
        ids=np.array(ids),
        phrases=np.array(marks),
        sizes=np.array(counts),
        x=np.maximum(xx, 0).astype("<u2"),
        y=yy.astype("<u2"),
    )
    return result, dict(output)


def compiler(folder):
    program = Path(folder) / "matches"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-Wextra",
            "-Wall",
            "-Werror",
            s.R / "matches.cpp",
            "-o",
            program,
        ],
        check=True,
    )
    return program


def overlap(program, x, y, corpora):
    if x.shape != (len(y), 64) or y.shape != (len(x), 10, 4):
        raise ValueError("Field dimensions")
    data = np.repeat(x[:, None], 10, axis=1).astype("<u2")
    data[:, :, 30:34] = y
    run = subprocess.run(
        [program, str(10 * len(x)), *corpora],
        input=data.tobytes(),
        capture_output=True,
        check=True,
    )
    hits = np.frombuffer(run.stdout, dtype=np.uint8).reshape(len(corpora), len(x), 10)
    if hits.max() > 1:
        raise ValueError("Invalid hits")
    logs = [z.split() for z in run.stderr.decode().splitlines()]
    return hits.astype(bool), dict(
        searchable=int(logs[0][1]), windows=[int(v) for _, v in logs[1:]]
    )


def matched(sizes, hits):
    return np.logical_or.reduceat(hits.any(-1), np.cumsum(sizes) - sizes)


def count(fields, f):
    x, y, hits = fields["x"][f], fields["y"][f], fields["matches"][f]
    sizes = fields["sizes"]
    sets = [np.unique(z, axis=0).shape[0] for z in y]
    groups = 0
    following = 0
    singleton = 0
    for i, n in zip(np.cumsum(sizes) - sizes, sizes, strict=True):
        q = x[i : i + n]
        groups += len(set(z.tobytes() for z in q)) != n
        following += int((q == np.roll(q, -1, axis=0)).all(1).sum())
        singleton += int(n == 1)
    return dict(
        groups=len(y),
        blanks=len(x),
        incomplete_print_options=int((y == 0).any(-1).sum()),
        partial_groups=int((y == 0).any((1, 2)).sum()),
        colliding_groups=len(sets) - sets.count(10),
        known_letters=int(((x > 0) & (x < s.V)).sum()),
        silent_positions=int((x == 0).sum() - 4 * len(x)),
        padding=int((x == s.V).sum()),
        duplicate_context_groups=int(groups),
        unique_contexts=len(set(z.tobytes() for z in x)),
        identical_exchanges=following,
        singletons=singleton,
        train_group_hits=[int(matched(sizes, a).sum()) for a in hits],
        train_groups=int(matched(sizes, hits.any(0)).sum()),
        train_gap_hits=int(hits.any((0, 2)).sum()),
        train_choice_hits=int(hits.any(0).sum()),
    )


def index(fields, folder, f):
    # Store original option pixels once. Their content addresses double as return values.
    indices = {}
    with ZipFile(folder / (FACES[f] + ".zip"), "x") as archive:
        for d in fields.values():
            keys = []
            for row in d["phrases"].tolist():
                for word in row:
                    if word not in indices:
                        mark = g.print_cells(word, f).framed(4)
                        key = c.digest(mark)
                        if key + ".png" not in archive.NameToInfo:
                            archive.writestr(key + ".png", mark)
                        indices[word] = key
                    keys.append(indices[word])
            d["address_" + FACES[f]] = np.array(keys, dtype="S64").reshape(-1, 10)
        return dict(phrases=len(indices), pictures=len(archive.namelist()))


def dataset(meta, split):
    if split not in s.SPLITS:
        raise ValueError(split)
    key = split + ".npz"
    with np.load(c.check(FIELDS / key, meta["files"][key]), allow_pickle=False) as z:
        data = dict(z)
    if data["x"].shape != (2, EXPECTED[split][1], 64) or data["y"].shape != (
        2,
        EXPECTED[split][0],
        10,
        4,
    ):
        raise ValueError("Unexpected material")
    return data


def main(pin):
    t = s.begin("material")
    if pin != s.EDITION or FIELDS.exists():
        raise ValueError("Check edition or existing data")
    cv2.setNumThreads(1)
    data, b = s.training()
    b |= (
        s.bind(s.R / "matches.cpp", s.R / "material.py", s.M / "shape_names.py")
        | c.common()
    )
    raw = {split: packet(split) for split in s.SPLITS}
    reader = Reader(g.Palette.open(s.WEIGHTS / "atlas.npz"))
    files = [s.bank(k) for k in CORPORA]
    for path in files:
        c.check(path, data["files"][path.name])
    result = {}
    fields = {}
    with TemporaryDirectory(dir=s.W) as tmp:
        folder = Path(tmp) / "fields"
        folder.mkdir()
        program = compiler(tmp)
        for split in s.SPLITS:
            row, p = encode(split, reader)
            print(split, "rasterized", flush=True)
            fields[split] = row
            windows = []
            matches = []
            for f in range(2):
                if (
                    f
                    and np.array_equal(row["x"][0], row["x"][1])
                    and np.array_equal(row["y"][0], row["y"][1])
                ):
                    hits, info = matches[0], windows[0]
                else:
                    hits, info = overlap(
                        program,
                        row["x"][f],
                        np.repeat(row["y"][f], row["sizes"], axis=0),
                        files,
                    )
                if info["windows"] != [data["groups"][k]["windows"] for k in CORPORA]:
                    raise ValueError("All training rows required")
                windows.append(info)
                matches.append(hits)
            row["matches"] = np.stack(matches)
            result[split] = dict(
                p,
                windows=windows,
                faces={name: count(row, i) for i, name in enumerate(FACES)},
            )
            print(split, "screened", flush=True)
        common = [
            len(
                set(q.tobytes() for q in fields["dev"]["x"][i])
                & set(q.tobytes() for q in fields["out"]["x"][i])
            )
            for i in range(2)
        ]
        addresses = {name: index(fields, folder, f) for f, name in enumerate(FACES)}
        for split, row in fields.items():
            np.savez(folder / (split + ".npz"), **row)
        digests = {path.name: c.sha(path) for path in folder.iterdir()}
        os.rename(folder, FIELDS)
    s.save(
        "material",
        t,
        b,
        files=digests,
        sources=raw,
        corpora=CORPORA,
        shared_contexts=common,
        aggregate=result,
        outputs=addresses,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
