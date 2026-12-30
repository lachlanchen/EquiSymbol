"""Delivery check before running the long questions. No benchmark example here."""

from io import BytesIO
import sys
from zipfile import ZipFile

import torch
import numpy as np
from . import study as s, emit as e, print_pages
from .study import c

# Engineering fixtures only. Nothing here is used to choose a model or estimate outcomes.
PAGES = (
    "During repairs to the main hall the library will use the town square. The information desk remains at the old building until June.",
    "Staff have moved the rare books to Green Street. Readers can make an appointment by writing to the librarian. Visits are limited to Tuesday afternoons.",
    "新館位於廣場東側。開放時間為上午九時至下午六時。讀者憑證入場，週一閉館。",
    "图书馆新增的阅览室将于十月重新开放。借阅台和复印机搬到了二楼。周末照常开馆。",
)
QUESTIONS = ("Where have the rare books moved?", "阅览室几月重新开放？")


def main(pin, camera):
    t, b = s.begin("practice", *e.dependencies(pin, camera), s.R / "practice.py")
    torch.set_num_threads(1)
    case = print_pages.Type()
    canvas = [next(case.draw(text))[1] for text in PAGES]
    results = {}
    for arm in s.ARMS:
        current = e.setup(camera, arm, "cpu")
        volume = current.open(canvas if arm != "typed" else PAGES)
        assert len(volume.fields) == 4
        checks = []
        for q in QUESTIONS:
            fresh = volume.inquiry(q)
            out = {mode: fresh.read(mode) for mode in e.MODES}
            raw = BytesIO()
            with ZipFile(raw, "w") as archive:
                write, keys = e.put(archive)
                result = [e.send(r, write) for r in out.values()]
                for r in result:
                    assert r["stop"] == "complete"
                exported = list(e.page_packets(volume, write))
            with ZipFile(raw) as sealed:
                assert set(sealed.namelist()) == keys
                for k in keys:
                    assert c.digest(sealed.read(k)) == k
            assert len(exported) == 4
            for j in range(4):
                sheet = fresh.readings[j]
                native = (
                    current.body.open(volume.pages[j].visual)
                    .ask(fresh.query.visual)
                    .output
                )
                x = e.engine.math.choose([sheet], [1])
                assert (x.word, x.start, x.end) == (
                    native.word,
                    native.left,
                    native.right,
                )
                assert np.isclose(
                    x.probability, native.probability, rtol=0.0, atol=2e-12
                )
            assert volume.ask(q, "three") == out["three"]
            checks.append(
                dict(
                    images=len(keys),
                    views=sum(f.windows for f in fresh.readings.values()),
                    packets=[v["ink"]["sha"] for v in result],
                )
            )
        results[arm] = checks
        del current, volume, fresh
    s.finish(
        "practice",
        t,
        b,
        roster=pin,
        camera=camera,
        checks=results,
        verified=True,
        reader_calls=24,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
