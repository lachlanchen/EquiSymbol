"""Choose a route before joining the archived answer scores."""

import sys
from time import perf_counter
import torch
from research.question_policy.routes import clean, endpoint, follow
from research.conditional_reading.emit import cycle
from . import fit, study as s
from .study import c

OUTPUT = "routes.gz"


def collect(model):
    values = {}
    invert = {}
    records = []
    original = 0.0
    for fields, marks in clean():
        own = back = (0.0, [])
        if marks is not None:
            n = fields["marks"]
            tic = perf_counter()
            own = model.observe(marks[n:], marks[:n])
            original += perf_counter() - tic
            back = model.observe(marks[: n - 1 : -1], marks[:n])
        for bank, item in ((values, own), (invert, back)):
            entries = bank.setdefault(endpoint(fields), [])
            assert len(entries) == fields["turn"]
            entries.append(item[0])
        records.append(
            dict(
                **fields,
                score=own[0],
                trace=own[1],
                reverse_score=back[0],
                reverse_trace=back[1],
            )
        )
    for name, bank, shift in (
        ("own", values, None),
        ("reverse", invert, None),
        ("displaced", values, cycle(values)),
    ):
        for r, v in zip(records, follow(records, bank, shift), strict=True):
            r[name] = v
    assert len(records) == 10379
    return records, original


@torch.inference_mode()
def main(pin):
    t, b = s.begin(
        "routes",
        s.R / "routes.py",
        s.R / "fit.py",
        s.old.R / "seal.py",
        s.old.R / "emit.py",
        s.old.path("seal"),
        s.old.path("read-full"),
        c.check(s.path("fit"), pin),
        s.E / "conditional_reader.py",
    )
    torch.set_num_threads(1)
    model = fit.restore(s.read("fit", pin))
    cases, elapsed = collect(model)
    size = c.rows(s.W / OUTPUT, cases)
    assert list(c.consume(s.W / OUTPUT, size)) == cases
    s.finish(
        "routes",
        t,
        b,
        files={OUTPUT: size},
        fit=pin,
        source=s.RUN,
        n=len(cases),
        calls=sum(not r["missing"] for r in cases),
        entered=sum(bool(r["own"] and r["own"]["entered"]) for r in cases),
        seconds=elapsed,
    )


if __name__ == "__main__":
    main(sys.argv[1])
