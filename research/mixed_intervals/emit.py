"""Predict from saved camera observations and typed questions without annotations."""

from collections import Counter
from time import perf_counter
import sys
import torch
from zipfile import ZipFile, ZIP_DEFLATED
from equisymbol.mixed_intervals import reader, sight
from research.mixed_quotes import write, read, study as prior
from research.marked_paragraphs import capture
from . import study as s, fit
from .study import c

CODE = [
    *fit.CODE,
    s.E / "reader.py",
    s.R / "emit.py",
    c.check(prior.path("read"), s.HELD),
]
INK = "regions.zip"
REPLIES = "regions.gz"


def issue(z, pen, layer, page, q, audit):
    if page is None:
        return dict(status="camera")
    try:
        y = reader.answer(pen, layer, page, q, audit=audit)
    except sight.Outside as reason:
        return dict(status=str(reason))
    packet = capture.save(z, y.pop("packet"))
    raw = y.pop("components")
    h = c.digest(raw)
    if h + ".edges" not in z.NameToInfo:
        z.writestr(h + ".edges", raw)
    return dict(status="answered", packet=packet, values=h, **y)


def main(pin):
    t, b = s.begin("emit", *CODE, c.check(s.path("fit"), pin), gpu=True)
    training = s.read("fit", pin)
    camera = prior.read("read", s.HELD)
    images = list(prior.rows(camera, read.DATA))
    assert len(images) == 676 == camera["total"]
    meter = write.prior.original.earlier.energy.energy()
    start = perf_counter()
    body, pen, frozen = write.restore()
    assert frozen == training["body"]
    layers = {a: fit.load(training, a, "cuda") for a in fit.POLICIES}
    torch.cuda.synchronize()
    loaded = perf_counter() - start
    rows = []
    calls = Counter()
    seconds = Counter()

    def run(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=1) as z, ZipFile(
            prior.file(camera, read.PAGES)
        ) as pages:
            for i, row in enumerate(images):
                page = capture.get(pages, row["page"]).eqr if row.get("page") else None
                assert len(row["questions"]) == 2
                audit = i % 41 == 0
                start1 = perf_counter()
                blind = issue(z, pen, layers["before"], page, None, audit)
                seconds["before"] += perf_counter() - start1
                calls["before"] += 1
                for j, k in enumerate(row["questions"]):
                    query = capture.get(pages, k).eqr
                    start1 = perf_counter()
                    ans = issue(z, pen, layers["read"], page, query, audit)
                    seconds["read"] += perf_counter() - start1
                    calls["read"] += 1
                    rows.append(
                        dict(
                            photo=row["photo"],
                            page=row.get("page"),
                            question=k,
                            ordinal=i,
                            j=j,
                            arms={"read": ans, "before": blind},
                        )
                    )
                if (i + 1) % 50 == 0:
                    print(
                        i + 1, len(rows), round(perf_counter() - start, 1), flush=True
                    )

    files = {INK: c.install(s.W / INK, run)}
    assert len(rows) == 1352 and calls == {"before": 676, "read": 1352}
    assert write.prior.training.frozen(body) == frozen
    files[REPLIES] = c.rows(s.W / REPLIES, rows)
    s.finish(
        "emit",
        t,
        b,
        files=files,
        fit=pin,
        board=meter,
        source=s.HELD,
        body=frozen,
        seconds=seconds,
        calls=calls,
        load=loaded,
        questions=len(rows),
        first_invocation=dict(
            stage="first blind interval",
            packets=0,
            invocation="9805ee2084a34fccb56fa5426e800910",
            log_sha256="b41ab040157d740b9b429aedd8a5c2cf39d7ef267da9011cadaf258ff94040f5",
            reason="int16 indices in inference instead of training int64",
        ),
        outcomes={
            k: Counter(x["arms"][k]["status"] for x in rows) for k in fit.POLICIES
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
