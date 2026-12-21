"""Separate direct search, conditional on complete closure of both question views."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from zipfile import ZipFile
import sys
import cv2
import numpy as np
import torch
from equisymbol.visual_dialogue import reading, glyph_query as g, search_ink as search
from research.printed_address import result as old, source as photos
from research.reading_field import study as gpu
from . import emit, seal, study as s
from .study import c, prior

LABELS = "known.jsonl.gz"
CROPS = "known.zip"


def access(pin):
    checks, b = s.read("seal", pin)
    if not checks["verified"]:
        raise ValueError("Unsealed replies")
    frozen, links, inputs, parts = seal.closure(checks["emit"])
    assert frozen["counts"] == checks["counts"] and links.items() <= b.items()
    tested = prior.read("recount", frozen["recount"])
    ref = prior.read("result", tested["result"])
    assert ref["seal"] == b[str(prior.path("seal"))]
    # Only now can direct name search open the majority strings.
    rows, written = old.joined(ref["seal"])
    assert [r["rgb"] for r in rows] == [r["rgb"] for r in inputs]
    b.update(emit.bound(s.R / "named.py", prior.R / "result.py"))
    return b, frozen, rows, written


def issue(out, net, entry, rows):
    with ZipFile(out / CROPS, "x") as z, ZipFile(photos.IMAGES) as pictures, (
        s.W / emit.CODE
    ).open("rb") as fd:
        archive = emit.Bank(z)

        def feed():
            for rec, row in zip(seal.records(entry), rows, strict=True):
                assert rec["ordinal"] == row["ordinal"] and rec["rgb"] == row["rgb"]
                for k in s.VIEWS:
                    target = rec["queries"][k]["code"]
                    if target is not None:
                        seal.from_bytes(fd, target)
                eye = seal.from_bytes(fd, rec["index"], len(rec["boxes"]))
                photo = photos.member(pictures, row)
                t = perf_counter_ns()
                raster = g.marks(reading.spelled(row["name"]))
                code = net.embed([raster])[0]
                score = search.scores(
                    np.array(rec["confidence"]), search.affinity(eye, code)
                )["reply"]
                k = int(score.argmax())
                delta = perf_counter_ns() - t
                reply = archive.add(photo, rec["boxes"][k])
                yield dict(
                    ordinal=rec["ordinal"],
                    id=row["id"],
                    rgb=row["rgb"],
                    query=c.digest(raster.tobytes()),
                    code=code.astype("<f4").tobytes().hex(),
                    choice=k,
                    score=float(score[k]),
                    ns=delta,
                    **reply,
                )

        c.rows(out / LABELS, feed())
        assert fd.read(1) == b""
    return len(archive.seen)


def main(pin):
    start = s.begin("named", True)
    b, rec, rows, _ = access(pin)
    for f in (LABELS, CROPS):
        if (s.W / f).exists():
            raise FileExistsError(f)
    details = {}
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with TemporaryDirectory(dir=s.W) as d:
        with gpu.device(details) as device:
            net = search.Search(
                None, search.restore("matcher", s.weight("matcher"), device), device
            )
            n = issue(Path(d), net, rec, rows)
        for f in (LABELS, CROPS):
            (Path(d) / f).rename(s.W / f)
    s.publish(
        "named",
        start,
        b,
        seal=pin,
        packets=n,
        sources=len(rows),
        gpu=details,
        files={f: c.sha(s.W / f) for f in (LABELS, CROPS)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
