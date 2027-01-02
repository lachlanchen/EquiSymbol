"""Issue the complete two-camera comparison before grading any returned signs."""

from collections import Counter
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo
import sys

from safetensors.torch import load_file
import torch

from equisymbol.answer_runs import decoder
from equisymbol.full_script import alphabet, model
from equisymbol.open_quote.pages import Book
from equisymbol.open_quote.pen import Pen
from research.answer_runs import study as original, course as first, emit as stream
from . import panel, training, study as s
from .study import c

ARMS = ("frozen", "shared", "free")
BOOK = "responses.jsonl.gz"
ZIP = "answers.zip"
CODE = [
    *training.FILES,
    s.R / "fit.py",
    s.R / "panel.py",
    s.R / "emit.py",
    original.R / "emit.py",
    "equisymbol/full_script/alphabet.py",
    "equisymbol/full_script/model.py",
    "equisymbol/paired_stream.py",
]


def batches(rows, fixed=False):
    """Width and source order only. Record membership for exact replay."""
    size = "fixed" if fixed else "positions"
    keep = []
    for i, r in enumerate(rows):
        if fixed:
            if not r.get("available"):
                continue
        elif not r["active"] or r["missing"]:
            continue
        keep.append(i)
    group = []
    for i in sorted(keep, key=lambda i: rows[i][size]):
        if group and (len(group) == 16 or (len(group) + 1) * rows[i][size] > 3072):
            yield group
            group = []
        group.append(i)
    if group:
        yield group


def build(net, tape, doc, name):
    art = "shared" if name == "frozen" else name
    fit = s.read(art, doc[art])
    assert fit["body"] == doc["body"]
    table = training.create(net, tape, name)
    assert training.frames(table) == fit["initial"]
    if name != "frozen":
        table.load_state_dict(
            load_file(str(s.file(fit, name + ".safetensors"))), strict=True
        )
        assert training.frames(table) == fit["terminal"]
    return table.requires_grad_(False).eval()


def models(standard, net, tag):
    if tag == "earlier":
        return standard, net
    if tag != "letters":
        raise ValueError("Expected camera set")
    wide = alphabet.expand(standard)
    return wide, model.Extension.install(standard, wide, net)


def bind(rows, tag):
    chosen = [r for r in rows if r["panel"] == tag]
    assert [r["index"] for r in chosen] == list(range(len(chosen)))
    return chosen


def frames(rows, z, g, tape):
    out = []
    for i in g:
        r = rows[i]
        p, q = panel.get(z, r["p"]), panel.get(z, r["q"])
        is_local = isinstance(tape, Book)
        a = decoder.Frames.see(tape.open(p, q) if is_local else tape, p, q)
        assert len(a.example.line) == r["positions" if is_local else "fixed"]
        if is_local:
            assert (
                len(a.tape.physical) == r["active"] and a.tape.overflow == r["overflow"]
            )
        out.append(a)
    return out


def produce(rows, z, pens, base, save):
    stats = {}
    tasks = {}
    for fixed in [True, False]:
        if fixed:
            if rows[0]["panel"] == "earlier":
                continue
            writers = {"barrier": base}
            tape = base.tape
        else:
            writers = pens
            tape = pens["shared"].book
        counts = {k: Counter() for k in writers}
        groups = list(batches(rows, fixed))
        start = perf_counter()
        for j, g in enumerate(groups):
            sites = frames(rows, z, g, tape)
            for label, writer in writers.items():
                tick = perf_counter()
                result = writer.batch(sites, "page") if fixed else writer.batch(sites)
                torch.cuda.synchronize()
                counts[label]["model_s"] += perf_counter() - tick
                for i, v in zip(
                    g, stream.collect(result, save, counts[label]), strict=True
                ):
                    assert label not in rows[i]["arms"]
                    rows[i]["arms"][label] = v
                    if not fixed:
                        hot = v["register"]
                        assert (hot["size"], hot["overflow"]) == (
                            rows[i]["active"],
                            rows[i]["overflow"],
                        )
                        counts[label].update(
                            local_marks=hot["returned"],
                            quotes_local=int(hot["returned"] > 0),
                        )
            if j == 0 or (j + 1) % 18 == 0:
                print(
                    rows[0]["panel"],
                    list(writers),
                    j + 1,
                    len(groups),
                    round(perf_counter() - start, 1),
                    flush=True,
                )
        for vals in counts.values():
            assert vals["issued"] == sum(map(len, groups))
        key = "fixed" if fixed else "local"
        tasks[key] = dict(
            batches=len(groups),
            elapsed_s=perf_counter() - start,
            queries=sum(map(len, groups)),
        )
        stats.update(counts)
    for r in rows:
        for k in ARMS:
            assert (k in r["arms"]) == bool(r["active"] and not r["missing"])
        assert ("barrier" in r["arms"]) == bool(
            r["panel"] == "letters" and r.get("available")
        )
    return dict(arms=stats, groups=tasks)


@torch.no_grad()
def main(pin):
    t, b = s.begin("responses", *CODE, c.check(s.path("panel"), pin), gpu=True)
    doc = s.read("panel", pin)
    inputs = [dict(**row, arms={}) for row in s.rows(doc, panel.INPUTS)]
    assert len(inputs) == doc["rows"] == 2678
    tape = first.tapes()
    meter = original.earlier.energy.energy()
    start = perf_counter()
    net = training.attach(tape)
    assert training.frozen(net) == doc["body"]
    tables = {arm: build(net, tape, doc, arm) for arm in ARMS}
    torch.cuda.synchronize()
    load = perf_counter() - start
    scores = {}
    seen = set()

    def run(f):
        with ZipFile(f, "w") as out:

            def save(payload):
                key = c.digest(payload)
                if key not in seen:
                    out.writestr(
                        ZipInfo(key + ".eqr"),
                        payload,
                        compress_type=ZIP_DEFLATED,
                        compresslevel=1,
                    )
                    seen.add(key)
                return key

            for tag in panel.PANELS:
                reader, body = models(tape, net, tag)
                book = Book(reader)
                pens = {a: Pen(book, body, table) for a, table in tables.items()}
                with panel.library(tag, doc["receipts"][tag]) as z:
                    scores[tag] = produce(
                        bind(inputs, tag), z, pens, decoder.Writer(reader, body), save
                    )
                print(tag, scores[tag], flush=True)

    files = {ZIP: c.install(s.W / ZIP, run), BOOK: c.rows(s.W / BOOK, inputs)}
    assert training.frozen(net) == doc["body"]
    s.finish(
        "responses",
        t,
        b,
        board=meter,
        panel=pin,
        files=files,
        total=len(inputs),
        load_s=load,
        comparisons=scores,
        distinct=len(seen),
        body=doc["body"],
        weights={arm: training.frames(table) for arm, table in tables.items()},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
