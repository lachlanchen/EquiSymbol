"""Use a single immutable bilingual writer on all fields. Only the camera changes."""

from collections import Counter, defaultdict
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import torch
from safetensors.torch import load_file

from equisymbol.answer_runs import decoder, release, tape as reading
from equisymbol.phrase_ink import restore
from equisymbol.full_script import alphabet, model
from research.phrase_ink import learn
from research.answer_runs import study as base, course, emit as prior
from . import study as s, capture
from .study import c

ANSWERS = "answers.jsonl.gz"
PACKETS = "quotes.zip"
TERMS = ("typed", "rows", "strokes", "other")
CODE = [
    *prior.CODE,
    s.R / "write.py",
    s.R / "capture.py",
    "equisymbol/full_script/alphabet.py",
    "equisymbol/full_script/model.py",
    "equisymbol/answer_runs/release.py",
    "equisymbol/full_script/desk.py",
    "tests/test_unified_writer.py",
]


def pairs(rows):
    by = {}
    for v in rows:
        k = (v["mode"], v["i"], v["face"])
        if k in by:
            raise ValueError("Repeated view")
        by[k] = v["fields"]
    ids = sorted({i for m, i, f in by if m == "typed"})
    n = len(ids)
    fonts = tuple(sorted({f for m, i, f in by if m == "strokes"}))
    if n < 2 or ids != list(range(n)) or len(fonts) != 2 or len(by) != n * 5:
        raise ValueError("Missing paired views")
    for mode in TERMS:
        eye = "strokes" if mode == "other" else mode
        for i in ids:
            source = (i + 1) % n if mode == "other" else i
            for face in ("",) if eye == "typed" else fonts:
                p = by[eye, source, face]["p"]["packet"]
                for q in range(2):
                    query = by[eye, i, face]["q" + str(q)]["packet"]
                    yield dict(
                        i=i, ask=q, src=source, face=face, mode=mode, p=p, q=query
                    )


def prepare(tables, p, q):
    left, right = tables
    small = left.inspect(p, q)
    # The local application chooses the same alphabet before compression.
    if any(small.blocked().values()):
        return "wide", right.inspect(p, q)
    return "base", small


def inputs(doc, tables):
    with ZipFile(s.file(doc, capture.FILES)) as bank:
        for v in pairs(s.rows(doc, capture.SOURCES)):
            if not v["p"] or not v["q"]:
                yield dict(v, table="base"), None, None
                continue
            p = capture.get(bank, v["p"])
            q = capture.get(bank, v["q"])
            key, example = prepare(tables, p, q)
            yield dict(v, table=key), example, p


def joint():
    t = course.tapes()
    return t, alphabet.expand(t)


def writers(tables, fit):
    old, new = tables
    assert fit["files"][learn.WEIGHTS] == release.READING
    body = reading.rotary(restore.restore(old.abc, seed=base.SEED))
    body.load_delta(load_file(str(base.file(fit, learn.WEIGHTS))))
    body.eval()
    body.enable(True)
    assert learn.signature(body) == fit["terminal"]
    return {
        "base": decoder.Writer(old, body),
        "wide": decoder.Writer(new, model.Extension.install(old, new, body)),
    }


@torch.no_grad()
def main(pin):
    t, b = s.begin(
        "answers",
        *CODE,
        c.check(s.path("capture"), pin),
        c.check(base.path("fit"), release.FIT),
        gpu=True,
    )
    doc = s.read("capture", pin)
    tables = joint()
    cases = list(inputs(doc, tables))
    tally = defaultdict(Counter)
    records = []
    for v, x, _ in cases:
        record = prior.fields(x, tally[v["mode"]])
        records.append(dict(**v, **record, answer=None))
    assert len(cases) == 1792
    meter = base.earlier.energy.energy()
    tick = perf_counter()
    pens = writers(tables, base.read("fit", release.FIT))
    torch.cuda.synchronize()
    elapsed = perf_counter() - tick
    timings = {}
    seen = set()

    def run(f):
        with ZipFile(f, "w") as z:

            def save(raw):
                key = c.digest(raw)
                if key not in seen:
                    z.writestr(
                        ZipInfo(key + ".eqr"),
                        raw,
                        compress_type=ZIP_DEFLATED,
                        compresslevel=1,
                    )
                    seen.add(key)
                return key

            for mode in TERMS:
                for key, pen in pens.items():
                    order = [
                        i
                        for i, v in enumerate(records)
                        if v["mode"] == mode and v["table"] == key
                    ]
                    jobs = [cases[i] for i in order]
                    groups = list(prior.groups(jobs, 3072, 16))
                    start = perf_counter()
                    for j, g in enumerate(groups):
                        frames = prior.interval(pen.tape, [jobs[i] for i in g])
                        answers = prior.collect(
                            pen.batch(frames, "page"), save, tally[mode]
                        )
                        for i, a in zip(g, answers, strict=True):
                            v = records[order[i]]
                            assert not v["missing"] and v["answer"] is None
                            v["answer"] = a
                        if j % 15 == 0:
                            print(
                                mode,
                                key,
                                j,
                                len(groups),
                                tally[mode]["issued"],
                                flush=True,
                            )
                    torch.cuda.synchronize()
                    timings[mode + "_" + key] = dict(
                        rows=len(order),
                        batches=len(groups),
                        seconds=perf_counter() - start,
                    )

    files = {PACKETS: c.install(s.W / PACKETS, run)}
    assert all(bool(v["missing"]) == (v["answer"] is None) for v in records)
    files[ANSWERS] = c.rows(s.W / ANSWERS, records)
    assert (
        learn.signature(pens["base"].net) == base.read("fit", release.FIT)["terminal"]
    )
    print(tally, timings, flush=True)
    s.finish(
        "answers",
        t,
        b,
        board=meter,
        files=files,
        load_s=elapsed,
        capture=pin,
        fit=release.FIT,
        update=release.READING,
        alphabet=alphabet.manifest(*tables),
        unique=len(seen),
        inputs=len(cases),
        calls=dict(tally),
        timings=timings,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
