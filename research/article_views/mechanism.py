"""Mechanism check on new concatenations of prior development articles."""

from time import perf_counter
from pathlib import Path
import tempfile
import sys
import numpy as np
from safetensors.torch import load_file

from radial.stream_folio import Folio
from radial.ilm.paper import BookInput
from research.reading_windows import build, calibrate, learning
from equisymbol import window_reader as m
from equisymbol.day.workbook import Record
from equisymbol.glyphs import Strip, _decode
from . import study as s, source
from .study import c
from .lesson import Lesson
from .runtime import chain


def predict(net, data, records):
    t = perf_counter()
    summary = calibrate.observe(net, data)
    assert np.isfinite(summary).all()
    print(summary.shape, round(perf_counter() - t, 2), flush=True)
    for entry, meta in zip(records, data.pages, strict=True):
        i, n, _, width, size = map(int, meta)
        assert width == len(entry["question"]) and size == len(entry["passage"])
        views = m.windows(size, width)
        values = summary[i : i + n].tolist()
        step = m.combine(views, width, values)
        yield step, values


def run(arm, data, records, path, painter):
    net = learning.init("cpu")
    net.load_state_dict(load_file(str(path)), strict=True)
    net.requires_grad_(False).eval().to("cuda")
    start = perf_counter()
    pictures = s.WORK / "typed" / arm
    pictures.mkdir(parents=True, exist_ok=False)
    result = []
    for row, (step, values) in zip(records, predict(net, data, records), strict=True):
        # The physical action here is the interval. Preserve all its actual
        # typed cells, including any without a character-level readback.
        answer = Folio(
            painter.stream(row["passage"][step.left : step.right]).blind().visual.cells
        )
        buf = Record()
        meta = buf.add("answer", answer)
        strip = Strip._unpack(meta, _decode(buf.blobs))
        assert strip.ink == answer
        for key, image in (
            (meta["packet"], strip.eqg),
            (meta["png"], strip.png),
            (meta.get("framed"), strip.framed),
        ):
            if key is None:
                assert image is None
                continue
            if (pictures / key).exists():
                c.check(pictures / key, key)
            else:
                (pictures / key).write_bytes(image)
        result.append(
            dict(
                id=row["key"],
                condition=arm,
                views=values,
                index=step.view,
                start=step.left,
                end=step.right,
                probability=step.conditional,
                strip=meta,
            )
        )
    key = f"typed/{arm}.gz"
    return key, c.rows(s.WORK / key, result), perf_counter() - start


def main(*pins):
    t, b = s.begin(
        "mechanism",
        s.ROOT / "mechanism.py",
        s.ROOT / "runtime.py",
        s.ROOT / "source.py",
        s.ROOT / "lesson.py",
        s.E / "day/workbook.py",
        s.E / "glyphs.py",
        s.E / "visible_reply.py",
        "radial/stream_folio.py",
        "radial/ilm/paper.py",
        "research/visual_evidence/project.py",
        "research/visual_evidence/sources.py",
        "research/visual_language/cache.py",
        "radial/stream_attention_transfer.py",
        "equisymbol/phrase_runs.cpp",
        *learning.files(),
        learning.s.R / "calibrate.py",
        source.infile("dev"),
        gpu=True,
    )
    weights, _ = chain(pins, b)
    gpu = s.energy.energy()
    data, counts = source.assemble(False)
    print(counts, flush=True)
    assert len(data)
    vals = {g for r in data for g in r["question"] + r["passage"]}
    with tempfile.TemporaryDirectory(dir=s.WORK) as tmp:
        root = Path(tmp)
        ids, ink, lex, addr = build.table(vals, root)
        geometry = build.geometry()
        np.save(root / "geometry.npy", geometry)
        description = build.encode(data, root / "mechanism", ids, lex, addr, geometry)
        files = c.pins(sorted(p for p in root.rglob("*") if p.is_file()))
        lesson = Lesson(dict(files=files), "mechanism", root=root)
        painter = BookInput("trained")
        outputs = {}
        seconds = {}
        for arm in s.METHODS:
            key, sha, seconds[arm] = run(arm, lesson, data, weights[arm], painter)
            outputs[key] = sha
            print(arm, round(seconds[arm], 2), flush=True)
        assert sum(f.stat().st_size for f in s.WORK.rglob("*") if f.is_file()) < 5 << 30
    s.finish(
        "mechanism",
        t,
        b,
        board=gpu,
        fits=pins,
        files=outputs,
        source=counts,
        projection=description,
        order=c.digest("".join(r["key"] for r in data)),
        seconds=seconds,
        ink=ink,
        arms=list(s.METHODS),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
