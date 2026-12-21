"""All paths of a reassigned prompt including physical glyph replay. No trained decoder."""

from io import BytesIO
import time
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image
import torch
from transformers import AutoProcessor

from equisymbol.visual_dialogue import surface, ink
from research.reading_field import fetch, emit as base
from research.reading_field.study import c, model as f
from research.visual_dialogue import responses
from research.matched_gaze import emit, audit, series as s


def pen(symbol):
    writer = surface.Surface()
    for t in (symbol, 151645):
        v = np.full(151936, -1.0)
        v[t] = 2.0
        writer.step(v)
    return writer.finish()


@pytest.mark.skipif(
    not (fetch.SOURCE / "tokenizer.json").exists(),
    reason="Original local processor unavailable",
)
def test_actual_input_tensors_and_reusable_marks(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(emit.d, "NOW", time.perf_counter)
    monkeypatch.setattr(f, "prefill", lambda net, request: request)
    observed = []

    def infer(net, request):
        observed.append(base.checksum(request))
        return pen(33)

    monkeypatch.setattr(f, "answer", infer)
    proc = AutoProcessor.from_pretrained(fetch.SOURCE, local_files_only=True)
    source = Image.fromarray(
        np.random.default_rng(9).integers(0, 256, (96, 80, 3), dtype=np.uint8)
    )
    buf = BytesIO()
    source.save(buf, format="PNG")
    coarse = f.plane(proc, source, f.OVERVIEW)
    a, b = [0, 0, 30, 30], [0, 5, 30, 35]
    note = BytesIO()
    test = BytesIO()
    pages = []
    items = []
    known = set()
    with ZipFile(note, "w") as z:
        for i, box in enumerate((a, b)):
            x = source.crop(box)
            question = f"Name shape {i}."
            req = f.ask(proc, question, coarse, f.plane(proc, x, f.ZOOM))
            previous = responses.archive(z, known, pen(32)) | dict(limit=f.CAP)
            record = dict(
                region=dict(
                    box=box, pixels=ink.visual_hash(x), **base.write_region(x, z, known)
                ),
                request=base.checksum(req),
                output=c.orjson.loads(c.orjson.dumps(previous)),
            )
            pages.append({k: record for k in s.MODES})
            items.append(
                dict(index=i, id=str(i), rgb=ink.visual_hash(source), question=question)
            )
    assert audit.independent(items) == [1, 0]
    calls = []
    with ZipFile(note) as origin, ZipFile(test, "w") as z:
        prior = {k: origin for k in s.MODES}
        shared = set()
        for j in (0, 1):
            v = emit.predict(items[0], j, None, proc, source, pages, prior, z, shared)
            calls.append(c.orjson.loads(c.orjson.dumps(v)))
    assert len(observed) == 1
    assert (
        calls[0]["arms"]["field"]["reuse"] == "intact"
        and calls[1]["arms"]["variable"]["reuse"] == "field"
    )
    with ZipFile(note) as origin, ZipFile(test) as out:
        archives = {k: origin for k in s.MODES}
        seen = set()
        for j, q in enumerate(calls):
            audit.inspect(
                proc, items[0], buf.getvalue(), pages, q, 0, j, archives, out, seen
            )
        assert seen == shared
        calls[1]["arms"]["variable"]["request"] = "wrong"
        with pytest.raises(AssertionError):
            audit.inspect(
                proc,
                items[0],
                buf.getvalue(),
                pages,
                calls[1],
                0,
                1,
                archives,
                out,
                seen,
            )
