"""Uncued bilingual reader transfer to three additional languages.

The input loader opens only the EQR packets and their addresses. We freeze
every source, question, decision and answer before consulting a reference.
"""

from collections import defaultdict, Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import torch
from safetensors.torch import load_file
from equisymbol.answer_runs import decoder, release, tape
from equisymbol.letter_parts import marks
from equisymbol.full_script import model, alphabet
from equisymbol.phrase_ink import restore
from research.answer_runs import emit, course, study as original
from research.full_script import study as previous
from research.phrase_ink import learn
from . import capture as pre, print_pages as photos, study as s
from .study import c

PACKETS = "answers.zip"
DECISIONS = "decisions.gz"
SHIFT = "displaced"
TYPED = "typed"
FACE = tuple(photos.r.FACES)
WRITTEN = (*pre.BOTH, SHIFT)


def schedule(rows):
    """Cyclic donor per typeface, in the actual source order."""
    lookup = {}
    pools = defaultdict(list)
    typed = []
    for v in rows:
        key = (v["rank"], v["face"], v["mode"])
        if key in lookup or v["mode"] not in (TYPED, *pre.BOTH):
            raise ValueError("Duplicated or unknown source condition")
        if v["mode"] == TYPED:
            assert v["face"] == ""
            typed.append(v)
            pools[v["lang"]].append(v["rank"])
        lookup[key] = v
    donors = {}
    for order in pools.values():
        if len(set(order)) != len(order) or len(order) < 2:
            raise ValueError("Insufficient separate source pages")
        donors.update(zip(order, order[1:] + order[:1], strict=True))
    if len(lookup) != len(typed) * (1 + len(FACE) * len(pre.BOTH)):
        raise ValueError("Missing print view")
    for r in typed:
        i = r["rank"]
        assert donors[i] != i
        yield dict(r, source=i)
        for face in FACE:
            for mode in WRITTEN:
                donor = donors[i] if mode == SHIFT else i
                reader = "parts" if mode == SHIFT else mode
                page = lookup[donor, face, reader]
                question = lookup[i, face, reader]
                assert question["lang"] == page["lang"] == r["lang"]
                yield dict(
                    rank=i,
                    lang=r["lang"],
                    face=face,
                    mode=mode,
                    source=donor,
                    p=page["p"],
                    q=question["q"],
                )


def examples(doc, wide):
    remembered = {}
    with ZipFile(s.file(doc, pre.PACKETS)) as z:

        def get(key):
            if key not in remembered:
                raw = photos.contents(z, key, "eqr")
                remembered[key] = (raw, wide.observed(raw))
            return remembered[key]

        for r in schedule(s.rows(doc, pre.READINGS)):
            if not r["p"] or not r["q"]:
                yield r, None, None
            else:
                page, marks = get(r["p"])
                x = wide.example(marks, get(r["q"])[1])
                yield r, x, page


def alphabet_pair():
    old = course.tapes()
    middle = alphabet.expand(old)
    wide = marks.extend(old, middle)
    meta = alphabet.manifest(old, wide)
    extra = alphabet.manifest(middle, wide)
    assert (extra["marks"], extra["forms"], extra["extra"]) == (10320, 200, 1248)
    return old, wide, dict(from_training=meta, from_previous=extra)


def load(old, wide, fit):
    net = tape.rotary(restore.restore(old.abc, seed=original.SEED))
    assert learn.signature(net) == fit["initial"]
    net.load_delta(load_file(str(original.file(fit, learn.WEIGHTS))))
    net.eval()
    net.enable(True)
    assert learn.signature(net) == fit["terminal"]
    return decoder.Writer(wide, model.Extension.install(old, wide, net))


@torch.no_grad()
def main(pin):
    t, b = s.begin(
        "replies",
        *previous.FILES,
        s.path("capture"),
        *pre.bindings(),
        c.check(original.path("fit"), release.FIT),
        s.R / "replies.py",
        gpu=True,
    )
    doc = s.read("capture", pin)
    population = s.read("population", doc["population"])
    fit = original.read("fit", release.FIT)
    assert fit["files"][learn.WEIGHTS] == release.READING
    old, wide, meta = alphabet_pair()
    cases = list(examples(doc, wide))
    tally = Counter()
    log = [dict(**r, **emit.fields(x, tally), reply=None) for r, x, raw in cases]
    groups = list(emit.groups(cases))
    assert len(cases) == 7 * population["passages"]
    seen = set()
    print("requests", len(cases), "batches", len(groups), tally, flush=True)
    board = original.earlier.energy.energy()
    start = perf_counter()
    pen = load(old, wide, fit)
    torch.cuda.synchronize()
    go = perf_counter()

    def run(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:

            def save(payload):
                return photos.push(z, seen, payload, "eqr")

            for j, group in enumerate(groups):
                batch = emit.interval(wide, [cases[i] for i in group])
                out = pen.batch(batch, "page")
                for i, item in zip(group, emit.collect(out, save, tally), strict=True):
                    assert not log[i]["missing"] and log[i]["reply"] is None
                    log[i]["reply"] = item
                if j == 0 or (j + 1) % 24 == 0:
                    print(
                        "replied",
                        j + 1,
                        len(groups),
                        tally["issued"],
                        round(perf_counter() - go, 3),
                        flush=True,
                    )

    files = {PACKETS: c.install(s.W / PACKETS, run)}
    torch.cuda.synchronize()
    elapsed = perf_counter() - go
    assert learn.signature(pen.net.body) == fit["terminal"]
    assert all(bool(v["missing"]) != (v["reply"] is not None) for v in log)
    assert tally["issued"] == sum(len(z) for z in groups)
    files[DECISIONS] = c.rows(s.W / DECISIONS, log)
    print(tally, elapsed, flush=True)
    s.finish(
        "replies",
        t,
        b,
        board=board,
        files=files,
        alphabet=meta,
        fit=release.FIT,
        weights=release.READING,
        capture=pin,
        batches=len(groups),
        total=len(cases),
        stats=tally,
        unique=len(seen),
        seconds=elapsed,
        load=go - start,
        rows=int(pen.net.rows.numel()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
