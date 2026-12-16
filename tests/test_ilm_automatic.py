"""Synthetic gates isolate the public contract. No held requests."""

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from equisymbol.automatic import Automatic
from equisymbol.pipeline import Pipeline
from equisymbol import Glyph, Pieces, Folio
from radial.ilm.language import Reply, Lens
from radial.ilm.library import Entry


def system(tmp_path, logit=0.0, found=True):
    torch.set_num_threads(1)
    records = []
    calls = []

    def lookup(title):
        records.append(title)
        assert title == title.strip_labels()
        return Entry(p.prepare("目").working.visual, "eyes") if found else None

    p = Pipeline(pages=lookup)

    def trace(prompt, *extra, **opt):
        cells = prompt.cells
        calls.append((prompt, extra, opt))
        return Reply(
            Folio(tuple(cells)).strip_labels(),
            Lens((None,) * len(cells)),
            "stop",
            tuple(dict(field="question", position=i, action="lift") for i in range(len(cells))),
        )

    p.model = SimpleNamespace(stream=p.layer.stream, write=trace)
    data = np.r_[np.zeros(576), logit].astype("<f8").tobytes()
    path = tmp_path / "policy"
    path.write_bytes(data)
    return Automatic(p, path, sha256(data).hexdigest()), records, calls


@pytest.mark.parametrize(
    "logit,found,status",
    [(0.0, True, "direct"), (-1.0, False, "direct"), (1.0, False, "absent"), (1.0, True, "located")],
)
def test_choice_and_output(tmp_path, logit, found, status):
    a, records, calls = system(tmp_path, logit, found)
    assert a.gate.reader is a.pipeline._selector.pointer
    unknown = Glyph.from_image(Image.new("L", (5, 7), color=9))
    r, z = a.answer(Pieces.external([b"hi"]), unknown, "山", maximum=17, pictures_only=True)
    assert z.question is r.question and r.status == r.record()["status"] == status
    assert len(records) == int(logit > 0)
    assert len(calls) == 1 and calls[0][2] == dict(maximum=17, project=False)
    if status == "located":
        assert records[0] == r.choice.request.title and r.record()["entry"] == "eyes"
        assert [x.field for x in z.citations] == ["source", "separator", "separator"] + ["question"] * 4
        assert z.visual.cells[-2] == unknown
        with pytest.raises(ValueError):
            replace(r, question=a.pipeline.prepare("different"))
        assert a.write(r).evidence == z.evidence and len(records) == 1
    else:
        assert z.source is None and z.visit is None
        assert calls[0][0] is r.question.working and calls[0][1] == (None,)


def test_overlength_and_options_do_not_touch_collection(tmp_path):
    a, records, calls = system(tmp_path, 1.0)
    r = a.route("山" * 257)
    assert r.status == "overlength" and r.choice.score is None
    with pytest.raises(TypeError):
        a.answer("x", pictures_only=0)
    with pytest.raises(ValueError):
        a.answer("x", maximum=True)
    assert not calls and not records


def test_bad_configuration(tmp_path):
    with pytest.raises(ValueError):
        Automatic(Pipeline(), tmp_path / "missing", "no")
    a, _, _ = system(tmp_path)
    with pytest.raises(ValueError):
        Automatic(a.pipeline, tmp_path / "policy", "no")


def test_rechecking_public_decision(tmp_path):
    from research.glyph_law.consult import serve as v

    a, _, _ = system(tmp_path, 1.0)
    r = a.route("xy")
    z = v.compare(a, [(r.question.working.visual, r.choice.record())])
    assert z["positives"] == 1
    # The explicit consultation API checks for a configured writer before generation.
    a.pipeline.writer = tmp_path
    a.pipeline.correction = None
    x, _ = v.call(a, "xy")
    assert x["route"]["status"] == "located"
    assert len(x["reply"]["citations"]) == 64
    with pytest.raises(AssertionError):
        v.compare(a, [(r.question.working.visual, None)])


def test_counts_keep_invalid_screens():
    from research.glyph_law.consult import serve as v

    stats = v.report(
        [
            dict(group="a", status="invalid", seconds=1.0),
            dict(group="b", status="absent", seconds=3.0, requested=True),
        ]
    )
    assert stats["a"]["cases"] == stats["all"]["requested"] == 1
    assert stats["all"]["cases"] == 2 and stats["all"]["median"] == 2.0
