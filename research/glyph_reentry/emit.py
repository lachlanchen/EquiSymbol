"""Replay only the writer outputs and original pictures. No answer annotation access."""

from collections import Counter
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns as now
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import cv2
import numpy as np
import torch
from equisymbol.visual_dialogue import (
    glyph_query as g,
    search_ink as search,
    print_location,
    reading,
)
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from research.printed_address import source as pages, seal as written, emit as archive
from research.reading_field import study as gpu
from . import study as s, train
from .study import c, prior

RECORDS = "choices.jsonl.gz"
PIXELS = "answers.zip"
CODE = "observations.bin"
FILES = (RECORDS, PIXELS, CODE)


def bound(*more):
    return s.bind(
        s.R / "emit.py",
        s.M / "search_ink.py",
        s.M / "word_vision.py",
        s.M / "print_location.py",
        prior.R / "seal.py",
        prior.R / "emit.py",
        "equisymbol/visible_reply.py",
        "radial/stream_exchange.py",
        "radial/stream_folio.py",
        "research/reading_field/study.py",
        "research/stream_runtime.py",
        "research/follow_ink/machine.py",
        *more,
    )


def issued(recount):
    v = prior.read("recount", recount)
    assert v["passed"] and v["matched"] == 1584
    r = prior.read("result", v["result"])
    ok = prior.read("seal", r["seal"])
    if not ok["passed"] or ok["emit"] != s.ISSUED:
        raise ValueError("Invalid writer release")
    closed, rows = written.release(s.ISSUED)
    assert len(rows) == 1584 and len(set(row["rgb"] for row in rows)) == 1349
    out = c.pins([prior.path(k) for k in ("recount", "result", "seal")])
    return rows, closed["parts"], out


def frames(rows, parts):
    i = 0
    with ZipFile(pages.IMAGES) as photos:
        for part in parts:
            root = archive.name(part["first"])
            with ZipFile(prior.W / (root + ".zip")) as z:
                for record in written.content(part):
                    src = rows[i]
                    assert all(
                        record[k] == src[k]
                        for k in ("ordinal", "id", "rgb", "grid", "size")
                    )
                    assert src["ordinal"] == i
                    packets = {}
                    logits = {}
                    for view in s.VIEWS:
                        req = record["views"][view]
                        q = i if view == "intact" else src["donor"]
                        assert req["question"] == q and req["print"] == rows[q]["print"]
                        packet = req["packet"]
                        raw = z.read(packet + ".eqg")
                        if c.digest(raw) != packet:
                            raise ValueError("Corrupt query")
                        packets[view] = raw
                        logits[view] = req["logits"]["distribution"]
                    yield src, pages.member(photos, src), packets, logits
                    i += 1
    if i != len(rows):
        raise ValueError("Missing source rows")


def field(hexdata, grid):
    return print_location.edges(
        np.frombuffer(bytes.fromhex(hexdata), "<f4").reshape(-1, 5), grid
    )


def compose(photo, box):
    crop = print_location.crop(photo, box)
    glyph = Glyph.from_image(crop)
    return glyph, Carrier.make(lexicon(), Folio((glyph,))).payload


class Bank:
    def __init__(self, z):
        self.z = z
        self.seen = set()

    def add(self, photo, box):
        glyph, data = compose(photo, box)
        h = c.digest(data)
        if h not in self.seen:
            self.z.writestr(
                ZipInfo(h + ".eqg"), data, compress_type=ZIP_DEFLATED, compresslevel=2
            )
            self.seen.add(h)
        return dict(box=box, packet=h, glyph=glyph.digest)


def store(fd, x):
    raw = np.asarray(x, dtype="<f4").tobytes()
    pos = fd.tell()
    if fd.write(raw) != len(raw):
        raise OSError("Short code write")
    return dict(offset=pos, bytes=len(raw), sha=c.digest(raw))


def cue(raw):
    return g.marks(reading.opaque(raw))


def observe(net, src, photo, packets, logits, fd, archive):
    t = now()
    site = net.inspect(photo)
    end = now()
    queries = {}
    details = {}
    for key in s.VIEWS:
        a = now()
        raster = cue(packets[key])
        code = net.embed([raster])[0] if raster is not None else None
        delta = now() - a
        queries[key] = code
        details[key] = dict(
            packet=c.digest(packets[key]),
            query_ns=delta,
            pixels=None if raster is None else c.digest(raster.tobytes()),
            code=None if code is None else store(fd, code),
        )
    info = dict(
        ordinal=src["ordinal"],
        id=src["id"],
        rgb=src["rgb"],
        size=src["size"],
        boxes=site.boxes.tolist(),
        confidence=site.confidence.tolist(),
        index=store(fd, site.codes),
        index_ns=end - t,
        queries=details,
        views={},
    )
    for key, partner in zip(s.VIEWS, reversed(s.VIEWS), strict=True):
        start = now()
        signal = field(logits[key], src["grid"])
        scores = search.scores(
            site.confidence,
            search.affinity(site.codes, queries[key]),
            search.log_map(site.boxes, site.size, *signal),
            search.affinity(site.codes, queries[partner]),
        )
        assert set(scores) == set(s.ARMS)
        best = {k: int(v.argmax()) for k, v in scores.items()}
        lap = now()
        arms = {
            k: dict(
                choice=i,
                score=float(scores[k][i]),
                **archive.add(photo, site.boxes[i].tolist()),
            )
            for k, i in best.items()
        }
        info["views"][key] = dict(
            arms=arms,
            map_sha=c.digest(bytes.fromhex(logits[key])),
            rank_ns=lap - start,
            all_crops_ns=now() - lap,
        )
    return info


def freeze(dir, net, rows, parts):
    tally = Counter()
    with (dir / CODE).open("xb") as fd, ZipFile(dir / PIXELS, "x") as z:
        archive = Bank(z)

        def feed():
            for src, pic, packets, logits in frames(rows, parts):
                info = observe(net, src, pic, packets, logits, fd, archive)
                tally.update(
                    rows=1,
                    requests=len(info["views"]),
                    proposals=len(info["boxes"]),
                    blank=sum(r["code"] is None for r in info["queries"].values()),
                )
                if tally["rows"] % 100 == 0:
                    print("inspected", dict(tally), flush=True)
                yield info

        c.rows(dir / RECORDS, feed())
    tally["packets"] = len(archive.seen)
    assert tally["rows"] == 1584 and tally["requests"] == 3168
    return tally


def main(detector, matcher, recount):
    t = s.begin("emit", True)
    weights = {}
    b = bound()
    for k, pin in zip(s.PARTS, (detector, matcher), strict=True):
        r, f = train.fitted(k, pin)
        b.update(f)
        weights[k] = r["weights"]
    if r["previous"] != detector:
        raise ValueError("Mismatched fits")
    rows, parts, checks = issued(recount)
    b.update(checks)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if any((s.W / f).exists() for f in FILES):
        raise FileExistsError("Outputs exist")
    details = {}
    with TemporaryDirectory(dir=s.W) as d:
        from pathlib import Path

        with gpu.device(details) as device:
            mark = now()
            net = search.Search.load(s.D, device)
            torch.cuda.synchronize()
            ready = now()
            counts = freeze(Path(d), net, rows, parts)
        c.verify(b)
        for f in FILES:
            (Path(d) / f).rename(s.W / f)
    s.publish(
        "emit",
        t,
        b,
        issued=s.ISSUED,
        recount=recount,
        detector=detector,
        matcher=matcher,
        weights=weights,
        files={f: c.sha(s.W / f) for f in FILES},
        load_ns=ready - mark,
        gpu=details,
        counts=counts,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
