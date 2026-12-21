"""Replay question pixels, proposed positions and actual writings before target use."""

from collections import Counter
import sys
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from radial.stream_folio import Folio

from research.pictured_catalogue.audit import VerifyInk, same
from . import study as s, transfer as t, emit
from .study import c
from .transfer import q, g, v


def read_line(image, old, alphabet, where):
    angle, windows = q.component_windows(image)
    if angle != old["angle"] or len(windows) != len(old["cells"]):
        raise ValueError("Camera layout")
    cells = []
    for (r, x, y, undo, view), raw in zip(windows, old["cells"], strict=True):
        name = raw["name"]
        if (
            raw["row"] != r
            or not (0 <= raw["rival"] <= 1.000001)
            or not np.isfinite(raw["best"])
        ):
            raise ValueError("Template scores")
        if name is None:
            box = q.box_at(x, y, undo, image.size)
        else:
            # Score each accepted name at native resolution again, independent
            # of the GPU used for first-round thumbnail proposals.
            m = where[name, bool(raw["serif"])]
            _, score, _, (dx, dy) = cv2.minMaxLoc(
                cv2.matchTemplate(view, alphabet.shapes[m], cv2.TM_CCOEFF_NORMED)
            )
            box = q.box_at(x + dx - q.opt.PAD, y + dy - q.opt.PAD, undo, image.size)
            if (
                m in alphabet.aliases
                or abs(score - raw["best"]) > 2.0e-6
                or raw["best"] < q.opt.MIN_SCORE
                or raw["best"] - raw["rival"] < q.opt.MIN_GAP
            ):
                raise ArithmeticError("Accepted cell no longer supported")
        if tuple(raw["box"]) != box:
            raise ValueError("Patch shifted")
        cells.append(q.Cell(**raw))
    result = q.Line(angle, tuple(cells))
    same(result.record(), old)
    return result


def revisit(photo, row, pointers, caption, direction, book, alphabet, where, put):
    line = read_line(photo, row["line"], alphabet, where)
    stream = line.stream(photo)
    if row["slots"] != t.stream_packet(stream, put):
        raise ArithmeticError("Candidate stream changed")
    votes = row["arms"]
    assert set(votes) == set(t.METHODS)
    for k, reader in pointers.items():
        point = reader.read(photo)
        same(point.record(), row["points"][k])
        expected = dict(
            site=None,
            name=v.from_point(point).name,
            source=k,
            box=point.record()["box"],
            packet=t.stream_packet(point.stream, put),
        )
        same(votes[k], expected)
    for k in q.METHODS:
        action = votes[k]
        if not line.accepts:
            same(action, votes["change"])
            continue
        scores = action["scores"]
        if len(scores) != len(line.positions) or not np.isfinite(scores).all():
            raise ValueError("Wrong proposal count")
        if k == "uniform" and any(scores):
            raise ValueError("Uniform")
        pos = line.positions[scores.index(max(scores))]
        cell = line.cells[pos]
        packet = t.stream_packet(Folio((stream.cells[pos],)), put)
        same(
            action,
            dict(
                name=cell.name,
                site=pos,
                box=list(cell.box),
                scores=scores,
                packet=packet,
                source="gap",
            ),
        )
    order = direction.read(photo)
    same(row["direction"], order)
    keys = {vote["name"] for vote in votes.values()}
    if len(keys) != len(row["pages"]) or keys != {
        page["name"] for page in row["pages"]
    }:
        raise ValueError("Missing proposed outcome")
    for page in row["pages"]:
        same(t.lookup(book, caption, order["reverse"], page["name"], put), page)
    return Counter(
        inputs=1,
        sites=len(line.cells),
        reading=int(line.accepts),
        routes=len(votes),
        pages=len(row["pages"]),
        sequences=sum(x["reply"] is not None for x in row["pages"]),
    )


def outputs(item, name):
    f = name + ".jsonl.gz"
    return c.consume(t.FOLDER / f, item["files"][f])


def main(pin):
    start = s.begin("readings")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    item, b = s.load("transfer", pin)
    s.check(item["files"], t.FOLDER)
    b0, runs, previous, enrolled, training = t.studies(item["recount"])
    if not b0.items() <= b.items():
        raise ValueError("Training references")
    b.update(s.bindings(s.P / "readback.py", "research/pictured_catalogue/audit.py"))
    pointer, caption, direction = t.actors()
    palette = g.Palette.open(
        c.check(emit.DATA / "atlas.npz", training["files"]["atlas.npz"])
    )
    alphabet = q.dictionary(pointer["change"].alphabet, palette)
    where = {(ch, bool(alphabet.face[i])): i for i, ch in enumerate(alphabet.names)}
    if len(where) != len(alphabet.names):
        raise ValueError("Nonunique display key")
    checked = {}
    with v.volume.library() as book, ZipFile(t.FOLDER / "glyphs.zip") as marks:
        archive = VerifyInk(marks)
        for name, cases, photos in t.panels(previous, enrolled):
            counts = Counter()
            with ZipFile(photos) as z:
                for k, (source, row) in enumerate(
                    zip(cases, outputs(item, name), strict=True), 1
                ):
                    assert source.items() <= row.items()
                    image = t.picture(z.read(source["png"] + ".png"), source)
                    counts.update(
                        revisit(
                            image,
                            row,
                            pointer,
                            caption,
                            direction,
                            book,
                            alphabet,
                            where,
                            archive.put,
                        )
                    )
                    if k % 64 == 0:
                        print(name, k, round(c.cost(start)["wall_s"], 1), flush=True)
            if counts["inputs"] != len(cases) or counts["routes"] != len(
                t.METHODS
            ) * len(cases):
                raise ArithmeticError("Coverage")
            checked[name] = dict(counts)
        archive.verify(item["packets"])
    s.finish(
        "readings",
        start,
        b,
        transfer=pin,
        checked=checked,
        packets=item["packets"],
        passed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
