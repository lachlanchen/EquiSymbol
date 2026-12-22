"""Control schedule, joining order and real visual packet round trip, with no model."""

from pathlib import Path
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pytest

from research.question_contrast import write as w, study as s, seal, paths
from research.visual_dialogue import common as c
from equisymbol.visual_dialogue import surface


def fake(n, j):
    turn = dict(ids=list(range(n)), planes=[dict(rgb="one"), dict(rgb="two")])
    return dict(
        source="one", key=str(j), sha="q", lang="AR", variants={"picture": turn}
    )


def test_schedule():
    items = [
        fake(k, j)
        for j, k in enumerate(
            [701, 910, 876, 416, 42, 42, 77, 22, 723, 1300, 521, 525, 634]
        )
    ]
    items[1]["variants"]["picture"] = {"error": "source"}
    batches, rejected = w.schedule(items, "picture")
    assert rejected == [1] and len(batches) > 1
    assert all(
        0 < len(b) <= 8 and max(a.n for a in b) * len(b) <= 4096 for b in batches
    )
    assert [a.i for batch in batches for a in batch] == sorted(
        (i for i in range(len(items)) if i != 1),
        key=lambda j: len(items[j]["variants"]["picture"]["ids"]),
    )
    assert len(s.KEYS) == 7 and ("ink", "exchange") not in s.KEYS


def test_all_address_check_and_gallery(monkeypatch):
    idx = surface.partner()

    def answer(text):
        return idx.joint.alphabet.encode(text) + (151645,)

    choices = [
        answer("قصير"),
        answer("長くて楽しい"),
        answer("Central"),
        answer("Closed"),
    ]
    lessons = [
        dict(examples=[dict(target=t) for t in pair])
        for pair in [choices[:2], choices[2:]]
    ]
    audit = paths.audit(lessons)
    assert (
        audit["addresses"] == 151645 and audit["compared_pairs"] == 2 and audit["exact"]
    )

    def run(net, queries, delta, limit):
        pens = []
        for reply in choices:
            pen = surface.Surface()
            for v in reply:
                logits = np.zeros(surface.SIZE, dtype=float)
                logits[v] = 1
                assert pen.step(logits) == v
            pens.append(pen.finish())
        return pens

    monkeypatch.setattr(w.ink_writer, "write", run)
    asks = [fake(56, i) for i in range(4)]
    cache = NS(turns=asks, prompts=lambda terms: [NS(ids=t["ids"]) for t in terms])
    batch, rejected = w.schedule(asks, "picture")
    assert not rejected
    with TemporaryDirectory() as tmp:
        monkeypatch.setattr(s, "W", Path(tmp))
        d = w.root("ink", "picture", 0)
        d.mkdir(parents=True)
        tag = c.digest("SIGNink_picture")
        meta = w.save(d, None, cache, batch, 0, tag)
        sha = c.save(d / "part.json", meta)
        report = dict(
            calls=4,
            failures=0,
            blocks=[dict(first=0, sha=sha)],
            input_errors=c.digest(b"[]"),
            schedule=w.storage.order(batch),
        )
        receipt = dict(signature="SIGN", conditions=dict(ink_picture=report))
        checked = seal.inspect("ink", "picture", cache, receipt)
        assert checked["status"]["complete"] == checked["cases"] == 4
        with ZipFile(d / w.GALLERY, "a") as archive:
            archive.writestr("spare", b"")
        with pytest.raises(ValueError):
            seal.inspect("ink", "picture", cache, receipt)
