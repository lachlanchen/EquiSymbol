"""Compare timing and evaluation decisions from the first predeclared document."""

from zipfile import ZipFile
from dataclasses import fields
from . import emit as e, study as s
import torch
import sys


def main(pin, eye):
    t, b = s.begin(
        "first-pass", *e.dependencies(pin, eye), s.R / "stability.py", gpu=True
    )
    torch.set_float32_matmul_precision("highest")
    rendered, docs, layout = e.open_inputs(pin, "en")
    before = s.energy.energy()
    reader = e.setup(eye, "pair", "cuda:0")
    with ZipFile(s.file(rendered, e.printout.IMAGES)) as z:
        r = docs[0]
        book = reader.open(list(e.pages(r, layout[0], z)))
    print(len(book.pages), flush=True)
    q = r["questions"][0]["text"]
    specs = ("sweep", "three")
    for m in specs:
        e.timed(book, q, m)
    measurements = []
    for j in range(3):
        tests = {m: e.timed(book, q, m)[0] for m in specs}
        call = book.inquiry(q)
        out = {m: call.read(m) for m in e.MODES}
        for m, test in tests.items():
            result = out[m]
            same = {
                key: getattr(result, key) == getattr(test, key)
                for key in ("windows", "field", "mode")
            }
            for key, f, g in (
                ("action", result.action, test.action),
                ("output", result.output, test.output),
            ):
                for field in fields(f):
                    a = getattr(f, field.name)
                    b0 = getattr(g, field.name)
                    name = key + "_" + field.name
                    if a != b0:
                        same[name] = (
                            float(abs(a - b0)) if isinstance(a, float) else "different"
                        )
            print(j, m, same, flush=True)
            measurements.append(dict(attempt=j, arm=m, checks=same))
    s.finish("first-pass", t, b, board=before, measurements=measurements)


if __name__ == "__main__":
    main(*sys.argv[1:])
