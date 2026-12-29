"""A closed loop with small random weights. No development samples loaded."""

from zipfile import ZipFile
from time import perf_counter
from PIL import Image, ImageDraw
import numpy as np
import pytest
import torch
from equisymbol.document_eye import observe as v, reader, runtime, neighbors, reread
from equisymbol.ink_span import context
from radial.stream_folio import png
from safetensors.torch import save_file
from research.reading_neighbors import study as h, seal, write as w, learning as m
from research.reading_neighbors.study import c


class Camera:
    device = torch.device("cpu")

    @staticmethod
    def measured(count):
        y = v.blank(count)
        y[:, :5] = np.arange(5)
        y[:, 5:10] = [0.50, 0.25, 0.125, 0.0625, 0.0625]
        return y

    def page(self, photo):
        coords = np.float32(
            [[9, 12, 15, 18], [24, 12, 15, 18], [39, 12, 15, 18], [54, 12, 15, 18]]
        )
        coords = coords[: {80: 4, 96: 0, 102: 2}[photo.width]]
        return v.View(photo.size, coords, self.measured(len(coords)), len(coords))

    def cells(self, cells):
        return self.measured(len(cells))


def test_interface_and_independent_observer(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "W", tmp_path)
    monkeypatch.setattr(m, "now", perf_counter)
    units = []
    bundle = tmp_path / h.PHOTOS
    with ZipFile(bundle, "w") as f:
        for i, width in enumerate([80, 96, 102]):
            photo = Image.new("RGB", (width, 27), "white")
            ImageDraw.Draw(photo).polygon(
                [(0, 5), (72, 23), (52, 12)], fill=(30, 6, 11 + i)
            )
            rgb = png(photo)
            mark = bytes([128 + i]) * 128
            units.append(
                dict(
                    index=i,
                    binary=mark,
                    ink=c.digest(mark),
                    size=list(photo.size),
                    sha=c.digest(rgb),
                )
            )
            f.writestr(units[-1]["sha"], rgb)
    source = dict(files={h.PHOTOS: c.sha(bundle)})
    torch.manual_seed(978)
    encoder = context.Reader(5, depth=1)
    encoder.directions.normal_(0, 0.02)
    encoder.marker.normal_(0, 0.02)
    model = reader.PageReader(encoder).eval()
    small = neighbors.Context().eval()
    base = runtime.Reader(Camera(), model, {}, list("禾木未本末"), "base")
    asset = tmp_path / m.STATE
    save_file(small.state_dict(), str(asset))

    def attach(pin):
        return reread.Reader.attach(
            base, asset, sha256=pin, base_sha256="base", policy="reread"
        )

    eye = attach(c.sha(asset))
    with pytest.raises(ValueError):
        attach("0" * 64)
    generated = []
    record = tmp_path / w.CROPS
    with ZipFile(record, "w") as archive:
        w.collect(eye, source, units, archive, generated)
    assert generated[1]["delivered"]["original"]["stop"] == "no_marks"

    def output(name):
        return dict(
            n=3,
            files={
                w.CROPS: c.sha(record),
                w.LEDGER: c.rows(tmp_path / name, generated),
            },
        )

    original = output(w.LEDGER)
    stats = seal.audit(original, source, units, base.labels)
    assert stats["photos"] == 3 and stats["paths"] == 12 and stats["spellings"] == 24
    assert stats["replies"] == 8
    from research.reading_neighbors import grade as g, verification as check
    from research.reading_neighbors import fit, preflight, reserve

    assert all(callable(x.main) for x in [fit, preflight, reserve])
    vocab = {ch: n for n, ch in enumerate(base.labels)}
    monkeypatch.setattr(g.atlas, "names", lambda: (vocab, base.labels))
    refs = {
        i: dict(
            document=["禾", "木"],
            document_bbox=[[2, 16, 3, 21], [17, 31, 3, 21]],
            labels=["B", "O"],
            answer=["禾"],
        )
        for i in range(3)
    }
    monkeypatch.setattr(g.scoring, "truth", lambda *_: refs)
    grades = list(g.evaluate(original, source, units))
    report = g.summarize(grades)
    assert report["optical"]["unlabeled"] == 1
    assert report["optical"]["totals"]["labels"] == 4
    assert check.validate(grades, original, source, units) < 1e-8
    assert check.reductions(report, grades) < 1e-10
    report["means"]["reread"]["exact"] += 1
    with pytest.raises(AssertionError):
        check.reductions(report, grades)
    generated[2]["readings"]["page"] = "xxx"
    forged = output("changed.gz")
    with pytest.raises(ValueError):
        seal.audit(forged, source, units, base.labels)
    (tmp_path / "changed.gz").replace(tmp_path / w.LEDGER)
    with pytest.raises(AssertionError):
        seal.audit(forged, source, units, base.labels)
