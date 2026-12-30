"""Generate the complete reserved paper runs with the original question-only ledger."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
from time import perf_counter
import sys

import numpy as np
import torch
from equisymbol import printed_paper, line_capture as lc, paper_reader
from research.paper_on_desk import emit as prior, study as ps
from . import study as s, sources
from .study import c


class Traced:
    def __init__(self, reader):
        self.query = reader.query
        self.load = reader.open
        self.lines = []

    def trace(self, address, block):
        boxes = [rect for rect, cuts in block.lines]
        assert address.field == len(self.lines)
        rows = []
        for i, (rect, cuts) in enumerate(block.lines):
            if lc.diagnostic(address, boxes, i):
                rows.append(
                    dict(
                        box=rect,
                        number=i,
                        marks=len(cuts),
                        cuts=np.asarray(cuts, dtype="<i4").tobytes(),
                    )
                )
        self.lines.append(rows)

    def open(self, *args):
        self.lines = []
        return self.load(*args, trace=self.trace)


def filenames(arm, group):
    name, log, pack = sources.stage(arm, group)
    assert not (s.W / log).exists() and not (s.W / pack).exists()
    return name, log, pack


def main(arm, group, pre, download):
    name, log, pack = filenames(arm, group)
    t, b = s.begin(
        name,
        *sources.sources(),
        s.R / "emit.py",
        ps.R / "emit.py",
        c.check(s.path("practice"), pre),
        c.check(s.path("downloads"), download),
        gpu=True,
    )
    practice = s.read("practice", pre)
    assert len(practice["arms"]) == 2 and all(
        v["counts"]["questions"] == 15 for v in practice["arms"].values()
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    board = s.energy.energy()
    tic = perf_counter()
    base = paper_reader.Reader.load(device="cuda:0", graphs=True)
    if arm == "region":
        engine = base
        weight = None
    else:
        path, weight = sources.assets(practice["release"], arm)
        b.update(c.pins([path]))
        cam = lc.Camera.load(path, weight, "cuda:0")
        engine = Traced(printed_paper.Reader(base, cam))
    torch.cuda.synchronize()
    timer = Counter(restore=perf_counter() - tic)
    counts = Counter()
    written = set()
    with TemporaryDirectory(dir=s.W) as temp:
        where = Path(temp) / pack
        with ZipFile(where, "x", allowZip64=True) as archive:

            def store(data, compress=False):
                k = c.digest(data)
                if k not in written:
                    archive.writestr(
                        k, data, compress_type=ZIP_DEFLATED if compress else ZIP_STORED
                    )
                    written.add(k)
                return k

            def assemble():
                for row, pdf, qs in sources.records(download, group):
                    data = prior.observe(engine, row, pdf, qs, store, timer)
                    counts["papers"] += 1
                    counts["questions"] += len(qs)
                    if not data["error"]:
                        counts["paper_open"] += 1
                        for k in ("pages", "segments", "marks", "lost"):
                            counts[k] += data["meta"][k]
                        if arm != "region":
                            for reg, rows in zip(
                                data["regions"], engine.lines, strict=True
                            ):
                                for v in rows:
                                    v["cuts"] = store(v["cuts"], True)
                                reg["rows"] = rows
                                counts["possible_lines"] += len(rows)
                            counts["lines"] += data["meta"]["lines"]
                        for rec in data["requests"]:
                            counts["read"] += int(not rec["error"])
                            for k, v in rec.get("arms", {}).items():
                                counts["reply/" + k] += int(
                                    v["packet"]["reply"] is not None
                                )
                    print(
                        name,
                        counts["papers"],
                        round(perf_counter() - tic, 1),
                        flush=True,
                    )
                    yield data

            digest = c.rows(s.W / log, assemble())
        where.rename(s.W / pack)
    assert (
        counts["papers"] == 44
        and counts["questions"] == dict(new=149, earlier=148)[group]
    )
    files = {log: digest, pack: c.sha(s.W / pack)}
    s.finish(
        name,
        t,
        b,
        board=board,
        arm=arm,
        group=group,
        practice=pre,
        downloads=download,
        weights=weight,
        counts=dict(counts),
        entries=len(written),
        files=files,
        durations=dict(timer),
        elapsed=perf_counter() - tic,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
