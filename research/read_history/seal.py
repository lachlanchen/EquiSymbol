"""Close every picture, direction and ordered glyph reply before testing."""

from collections import Counter
import math
import sys
from zipfile import ZipFile
import torch
import cv2
from radial.stream_folio import Folio
from research.pictured_catalogue.audit import VerifyInk, same
from . import study as s, emit
from .study import t, back


def ordering(order):
    offsets = []
    for j, u in enumerate(order["trials"]):
        values = u["logits"]
        assert len(values) == 2 and all(map(math.isfinite, values))
        x = values[j % 2] - values[1 - j % 2]
        assert x == u["difference"]
        offsets.append(x)
    assert len(offsets) == 4 and sum(offsets) / 4 == order["mean"]
    assert (sum(offsets) < 0) == order["reverse"] and (offsets[0] < 0) == order[
        "single"
    ]


def locate(im, vote, subject, point, put, grid, where):
    rec = vote["location"]
    if rec.get("source") == "gap":
        line = back.read_line(im, rec["line"], grid, where)
        offsets = rec["scores"]
        assert (
            line.accepts
            and len(offsets) == len(line.positions)
            and all(map(math.isfinite, offsets))
        )
        site = line.positions[offsets.index(max(offsets))]
        assert rec["site"] == site and rec["name"] == subject == line.cells[site].name
        assert tuple(rec["box"]) == tuple(line.cells[site].box)
        sample = line.stream(im).cells[site]
        assert sample.digest == rec["crop"]
        packet = t.stream_packet(Folio((sample,)), put)
    else:
        q = point.read(im)
        same(rec, q.record())
        assert subject == t.v.from_point(q).name
        packet = t.stream_packet(q.stream, put)
    assert vote["packet"] == packet


@torch.inference_mode()
def main(pin):
    now = s.start("seal")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    record, b = s.load("emit", pin)
    src, links = s.load("source", record["source"])
    prior, run, _, cases, archive = s.preceding()
    assert prior.items() <= links.items() <= b.items()
    point, caption, local = t.app.optics(t.POINT_FIT, small=True)
    palette = emit.h.g.Palette.open(
        emit.h.verified(emit.h.ROOT / "atlas.npz", emit.h.ATLAS)
    )
    grid = t.q.dictionary(point.alphabet, palette)
    index = {(k, bool(grid.face[i])): i for i, k in enumerate(grid.names)}
    assert len(index) == len(grid.names)
    counts = {}
    with ZipFile(s.W / "marks.zip") as z:
        bank = VerifyInk(z)
        for key, n in s.SAMPLES.items():
            stats = Counter()
            with s.edition(key) as book:
                data = s.inputs(key, book, run, cases, archive, src)
                for (raw, im, old), y in zip(data, s.outputs(key, record), strict=True):
                    assert raw.items() <= y.items()
                    subject = y["name"]
                    if old is None:
                        locate(im, y["vote"], subject, point, bank.put, grid, index)
                    else:
                        assert y["vote"] is None
                    x = local.read(im)
                    same(y["local"], x)
                    ordering(y["order"])
                    assert y["methods"] == emit.methods(x, y["order"])
                    copies = [
                        t.lookup(book, caption, rev, subject, bank.put)
                        for rev in [False, True]
                    ]
                    same(copies, y["pages"])
                    emit.replay(old, subject, x, copies)
                    stats.update(
                        verified=1,
                        previous=int(old is not None),
                        trials=4,
                        emitted=sum(v["reply"] is not None for v in copies),
                    )
                    if stats["verified"] % 128 == 0:
                        print(key, stats["verified"], flush=True)
            assert stats["verified"] == n
            counts[key] = dict(stats)
        bank.verify(record["packets"])
    s.finish(
        "seal", now, b, emit=pin, source=record["source"], counts=counts, passed=True
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
