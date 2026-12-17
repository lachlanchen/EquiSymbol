"""Failure retention, media provenance, and the cost schedule on synthetic articles."""

from hashlib import sha256

import pytest

from . import emit, grade, requests as q, reserve as r, selection


def test_roles():
    registered = {name: name for name in ("reader", "installed")}
    assert grade.analysis.CANDIDATE in registered and grade.analysis.BASELINE in registered
    n = 0
    docs = []
    photos = []
    for i, k in enumerate(r.NAMES):
        for j in range(r.MIN + 2 * i):
            n += 1
            docs.append(dict(id=str(n), key=k, questions=["A?", "B?"]))
            photos.append(dict(id=str(n), sans=str(n) + "-A", serif=str(n) + "-B"))
    plan = list(q.addresses(docs, photos))
    for name in registered:
        rows = list(emit.work(docs, photos, name))
        assert len(rows) == n * 8
        assert len(list(q.sweeps(rows))) == 768
        aligned = [x for x in rows if x["condition"] == "aligned"]
        originals = [x for x in plan if x[2] != "question"]
        assert len(aligned) == len(originals)
        for rec, (d, j, v, h, t) in zip(aligned, originals, strict=True):
            assert (rec["id"], rec["slot"], rec["format"], rec["raster"], rec["clock"]) == (
                d["id"],
                j,
                v,
                h,
                t,
            )
            assert rec["question"] == sha256(d["questions"][j].encode()).hexdigest()


def test_guarded(tmp_path, monkeypatch):
    for m, p in ((emit, "OUT"), (selection, "OUT"), (grade.generator, "OUT")):
        file = tmp_path / m.__name__
        file.write_text("not a prior release")
        monkeypatch.setattr(m, p, file)
    with pytest.raises(ValueError):
        selection.verified("f" * 64)
    with pytest.raises(ValueError):
        emit.closed("1" * 64)
    with pytest.raises(ValueError):
        grade.generator.check("8" * 64)
    with pytest.raises(ValueError):
        grade.recount("3" * 64, "0" * 64)
