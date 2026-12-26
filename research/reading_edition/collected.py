"""Read a browser-edited packet as one mixed question or a separate picture."""

from itertools import product
from io import BytesIO
import sys
from time import perf_counter

import torch
from PIL import Image

from equisymbol import ilm_reader
from equisymbol.visual_dialogue import print_run, reading
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio

from . import study as s
from .study import c, machine

KIT = s.A / "kit"
QUESTIONS = {
    "zh": "这三个字形中，哪些完全相同？",
    "en": "Which of these three drawings are identical?",
}


def samples(record):
    raw = {f: c.check(KIT / f, pin).read_bytes() for f, pin in record["files"].items()}
    glyphs = reading.opaque(raw["collection.eqg"])
    assert glyphs.fingerprint == record["collection"]
    x, y, z = glyphs.cells
    assert x == z and x != y
    a = (x, y)
    for lang, pattern in product(QUESTIONS, ("010", "100", "001", "101", "011", "110")):
        fig = Folio(tuple(a[int(i)] for i in pattern))
        question = reading.spelled(QUESTIONS[lang])
        whole = Folio(question.cells + fig.cells)
        original = pattern == "010"
        if original:
            assert fig == glyphs
        for tag in ("mixed", "separate"):
            browser = original and (tag == "separate" or lang == "zh")
            if browser:
                visual = Carrier.receive(
                    lexicon(), raw["mixed.eqg" if tag == "mixed" else "collection.eqg"]
                )
                assert visual.ink == (whole if tag == "mixed" else fig)
            else:
                visual = Carrier.make(lexicon(), whole if tag == "mixed" else fig)
            assert len(visual.unidentified) == 3
            yield (
                dict(language=lang, pattern=pattern, view=tag, from_browser=browser),
                ((visual, None) if tag == "mixed" else (QUESTIONS[lang], visual)),
            )


def main(pin, run):
    t = s.begin("collected", True)
    recorded = s.read("browser", pin)
    check = KIT / "inspection.json"
    report = c.read(check, run)
    c.verify(report["sources"])
    assert recorded["browser"]["cases"]["water"]["hash"] == report["source"]
    bindings = (
        c.pins(
            [
                check,
                s.path("browser"),
                s.R / "collected.py",
                s.A / "reuse.md",
                *[KIT / f for f in report["files"]],
            ]
        )
        | recorded["bindings"]
    )
    folder = s.A / "reuse"
    if folder.exists():
        raise FileExistsError(folder)
    rows = []
    store = {}
    first = machine.sample(0)
    now = perf_counter()
    with ilm_reader.opened("0", columns="off") as r:
        restored = s.tick()
        assert not r.about["camera"]
        for case, (question, page) in samples(report):
            for arm in ("original", "ink"):
                start = s.tick()
                details, data = ilm_reader.issue(
                    r, question, page=page, arm=arm, limit=96
                )
                elapsed = s.tick() - start
                for k, blob in data.items():
                    assert c.digest(blob) == details["files"][k]
                    key = details["files"][k] + ("." + k.rsplit(".", 1)[-1])
                    assert store.setdefault(key, blob) == blob
                line = reading.opaque(data["answer.eqg"])
                assert reading.take(question).glyphs == reading.opaque(
                    data["question/glyphs.eqg"]
                )
                if page is not None:
                    assert page.ink == reading.opaque(data["page/glyphs.eqg"])
                with Image.open(BytesIO(data["answer.png"])) as paper:
                    assert print_run.recover(paper, details["boxes"]) == line
                rows.append(dict(**case, arm=arm, seconds=elapsed, reply=details))
            print(
                "answered", case["language"], case["pattern"], case["view"], flush=True
            )
        assert len(rows) == 48 and not r._gate.active and not r._gate.delta.in_use
        gpu = dict(
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            restore_s=restored - now,
        )
    gpu.update(
        wall_s=perf_counter() - now, board_j=machine.consumed(first, machine.sample(0))
    )
    folder.mkdir()
    for k, data in store.items():
        (folder / k).write_bytes(data)
    s.publish(
        "collected",
        t,
        bindings,
        questions=QUESTIONS,
        cases=rows,
        gpu=gpu,
        files=c.pins(sorted(folder.iterdir())),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
