from dataclasses import replace
from hashlib import sha256
from zipfile import ZipFile
from base64 import b64encode
import numpy as np
import torch
import pytest
from radial.stream_glance_reader import Reader, Selector
from radial.stream_folio import Folio, Glyph
from research import audit_stream_scroll as audit

run = audit.run


def test_independent_assembly_all_grid_phases():
    rng = np.random.default_rng(1521)
    for q in [1, 79, 192, 573, 576]:
        for n in [1, 960 - q, 964 - q, 1874, 9511]:
            expected = tuple(audit.expected(q, n))
            assert run.geom.windows(q, n) == expected
            if n > 3000:
                continue
            values = [
                np.where(audit.sheet(b - a), rng.normal(size=(b - a, 96)).astype("f"), -np.inf)
                for a, b in expected
            ]
            actual, geom = run.geom.combine(q, n, values)
            direct, rms, gap, common = audit.materialized(
                q,
                n,
                values
                + (
                    [np.where(audit.sheet(n), rng.normal(size=(n, 96)).astype("f"), -np.inf)]
                    if len(values) > 1
                    else []
                ),
            )
            assert (rms, gap, common) == pytest.approx(
                (geom.rms, geom.offset_range, geom.shared), abs=1e-9
            )
            for name, win in actual.items():
                x, y, s = direct[name]
                assert (x, y) == (win.address.left, win.address.right)
                if len(expected) == 1 and name == "confidence":
                    # The serving shortcut preserves the original winning logit on one view.
                    all_values = values[0].astype(np.float64)
                    s -= np.logaddexp.reduce(all_values.ravel())
                assert abs(s - win.score) < 1e-10
                assert audit.unpack(b64encode(win.address.pack())) == (x, y)


def test_unauthentic_code_rejected():
    a = run.geom.Address(8191, 96)
    raw = bytearray(a.pack())
    raw[3] ^= 1
    assert a.receive(bytes(raw))[0] == a
    with pytest.raises(AssertionError):
        audit.unpack(b64encode(raw))


def test_collection_round_trip(monkeypatch, tmp_path):
    torch.manual_seed(97)
    rng = np.random.default_rng(235)
    q = Folio(tuple(Glyph(13, 19, rng.bytes(13 * 19 * 4)) for _ in range(18)))
    p = Folio(tuple(replace(g, method="") for g in q.cells * 25)).strip_labels()
    source = p.cells * 4

    def produce(_):
        for mode, doc in [("paragraph", p.cells), ("article", source)]:
            for view in run.CONDITIONS:
                yield (
                    dict(
                        lang="en",
                        index=0,
                        view=mode,
                        condition=view,
                        question=q.fingerprint,
                        page=run.data.digest(doc),
                        sizes=[len(q), len(doc)],
                    ),
                    q,
                    doc,
                )

    engine = run.Scroll(Reader(Selector("shift").eval().requires_grad_(False), compiled=False))
    monkeypatch.setattr(run, "sources", produce)
    monkeypatch.setattr(run, "ROWS", 4)
    report = run.collect(engine, None, tmp_path)
    assert report["totals"]["outputs"] == 24 and report["totals"]["same"] == 2
    seen = set()
    with ZipFile(tmp_path / "answers.zip") as z, (tmp_path / "logits.bin").open("rb") as f:
        for (_, _, cells), row in zip(
            produce(None), run.load_rows(tmp_path / "rows.gz", report["files"]["rows.gz"]), strict=True
        ):
            bands = audit.planes(row, f)
            assert audit.validate_answers(row, cells, bands, z, seen) < 1e-10
            row["arms"]["aligned"]["left"] += 1
            with pytest.raises(AssertionError):
                audit.validate_answers(row, cells, bands, z, seen)
        assert f.read() == b"" and seen == set(z.namelist())
    assert sha256((tmp_path / "logits.bin").read_bytes()).hexdigest() == report["files"]["logits.bin"]
