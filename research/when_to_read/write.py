"""Counterbalanced decisions with the frozen 8B reader on actual photographs."""

from base64 import b64encode
from time import perf_counter
from zipfile import ZipFile
import sys

from equisymbol.visual_dialogue import ink, prompt, reading, reference_action, surface
from research.visual_dialogue import common as c, prepare
from research.ink_prediction import learner, study as old
from research.reading_field import study as device
from . import study as s


def main(pin):
    t = s.begin("write", gpu=True)
    data = s.read("data", pin)
    b = data["bindings"] | s.bind(
        s.path("data"),
        s.R / "write.py",
        "research/reading_field/study.py",
        "research/ink_prediction/learner.py",
        "research/ink_prediction/study.py",
        "research/visual_dialogue/prepare.py",
        c.M / "prompt.py",
        c.M / "reading.py",
        c.M / "surface.py",
        "equisymbol/visual_trace.py",
    )
    rows, gpu = [], {}
    with device.restore(old.FOLDER, gpu) as (net, proc):
        prepare.address(proc)
        learner.classifier(net)
        surface.partner()
        with ZipFile(c.check(s.IMAGES, data["pictures"])) as f:
            for i, r in enumerate(c.consume(s.SOURCES, data["sources"])):
                start = perf_counter()
                raw = f.read(r["photo"] + ".png")
                assert c.digest(raw) == r["photo"]
                photo = ink.photo(raw)
                assert ink.visual_hash(photo) == r["rgb"]
                plane = prompt.Plane.prepare(proc, photo, prompt.ASK)
                choice, packet = reference_action.decide(net, proc, plane)
                mark = reading.restore({"glyphs.eqg": packet}).spelling()
                assert mark == ("A" if choice.book else "B")
                rows.append(
                    dict(
                        id=r["id"],
                        photo=r["photo"],
                        positions=plane.length,
                        first=choice.first,
                        second=choice.second,
                        margin=choice.margin,
                        carrier=b64encode(packet).decode("ascii"),
                        seconds=perf_counter() - start,
                    )
                )
                if (i + 1) % 32 == 0:
                    print(i + 1, "of", data["total"], flush=True)
    assert len(rows) == data["total"]
    s.publish(
        "write", t, b, data=pin, gpu=gpu, total=len(rows), raw=c.rows(s.RAW, rows)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
