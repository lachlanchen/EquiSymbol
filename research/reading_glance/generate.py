"""Collect every reply on the preselected pages before reading any target."""

from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys
import numpy as np
import torch
from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from equisymbol.document_eye import companion, pages
from equisymbol.language import open_model
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import print_run
from research.document_eye import raw
from research.document_eye.study import s
from . import study as g
from .study import c


def emit(app, album, i, arm, current, other, question):
    src = other if arm == "other_p" else current
    options = {}
    if arm in ("guided", "density", "other_q", "other_p"):
        vals = current["weight"][arm if arm.startswith("other_") else "normal"]
        options["boxes"] = src["frames"]
        options["membership"] = np.ones_like(vals) if arm == "density" else vals
    value = companion.write(
        app,
        src["picture"],
        question,
        budget=2560 if arm == "wide" else 896,
        arm="original" if arm == "original" else "ink",
        **options,
    )
    result = value.answer
    assert result.complete or result.stop in ("cap", "stop", "close")
    plate, addresses = print_run.proof(result.displayed.ink)
    files = {
        "decisions.eqg": Carrier.make(lexicon(), result.raw).payload,
        "written.eqg": result.displayed.payload,
        "written.png": png(plate),
    }
    for name, blob in files.items():
        album.writestr(ZipInfo(f"{i}/{arm}/{name}"), blob)
    return dict(
        **value.info,
        photo=src["index"],
        answer=result.record(),
        rectangles=addresses,
        files={k: c.digest(b) for k, b in files.items()},
    )


def collect(app, album, pin, records):
    with g.inputs(pin) as (item, units):

        def get(i):
            x = item(i)
            pic = raw.decode(x.pop("photo"))
            return dict(**x, index=i, picture=pic)

        current = get(0)
        for i, u in enumerate(units):
            other = get((i + 1) % len(units))
            original = current["question"]
            assert u["ink"] == c.digest(original)
            picture = pages.matte(
                print_run.proof(
                    pages.printed(original), width=1024, margin=0, leading=4
                )[0]
            )
            arms = {}
            for arm in g.order(i):
                arms[arm] = emit(app, album, i, arm, current, other, picture)
            records.append(
                dict(
                    index=i,
                    source=u["sha"],
                    question=u["ink"],
                    arms=arms,
                    order=g.order(i),
                )
            )
            current = other
            if (i + 1) % 8 == 0:
                print(
                    "pages",
                    i + 1,
                    "of",
                    len(units),
                    "peak",
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )


def main(pin):
    tick, bound = g.start(
        "generate",
        g.R / "generate.py",
        "research/train_stream_corpus.py",
        "research/named_drawings/study.py",
        "research/stream_runtime.py",
        gpu=True,
    )
    assert not torch.cuda.is_initialized()
    assert not (g.W / g.INK).exists() and not (g.W / g.ANSWERS).exists()
    rows = []
    initial = s.energy()
    start = perf_counter()
    with open_model() as reader:
        loaded = perf_counter()
        about = reader.about
        assert "4090" in torch.cuda.get_device_name(0)

        def run(f):
            with ZipFile(f, "w") as album:
                collect(reader._writers.app, album, pin, rows)

        files = {g.INK: c.install(g.W / g.INK, run)}
        took = perf_counter() - loaded
        usage = s.measure(initial)
    assert len(rows) == 256 and all(len(r["arms"]) == len(g.ARMS) for r in rows)
    files[g.ANSWERS] = c.rows(g.W / g.ANSWERS, rows)
    g.publish(
        "generate",
        tick,
        bound,
        files=files,
        guide=pin,
        count=len(rows),
        calls=len(rows) * len(g.ARMS),
        order=g.ARMS,
        components=about["components"],
        request=companion.REQUEST,
        limit=companion.LIMIT,
        backbone=about["backbone"],
        revision=about["revision"],
        load_s=loaded - start,
        generate_s=took,
        measure=usage,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
