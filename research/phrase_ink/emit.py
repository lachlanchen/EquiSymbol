"""Run the four prespecified systems on the same recovered visual streams."""

from collections import Counter
from time import perf_counter
import sys
from zipfile import ZipFile, ZIP_STORED
import numpy as np
import torch
from equisymbol.ink_translation.reading import Input
from equisymbol.phrase_ink import write, alphabet
from research.following_ink import emit as original
from . import study as s, choice, learn, bank
from .study import c

INK = "replies.zip"
ROWS = "replies.jsonl.gz"
ACCESS = "index.jsonl.gz"
BINDINGS = (
    [s.R / (k + ".py") for k in ("emit", "fit", "choice")]
    + learn.BINDINGS
    + [s.old.R / "emit.py", *original.BINDINGS]
)


def direct(row, abc, room, mode):
    # Independent comparison, without a compiled first-branch index.
    use = [j for j, p in enumerate(abc.paths) if len(p) <= room]
    top = max(use, key=lambda j: row[j])
    w = np.exp(np.asarray(row, dtype=np.float64) - float(row[top]))
    den = float(w[use].sum())
    keep = use if mode == "mark" else [top]
    i = 0
    while len(keep) > 1:
        z = {}
        for j in keep:
            path = abc.paths[j]
            k = path[i] if len(path) > i else 0
            z.setdefault(k, []).append(j)
        v = min(z, key=lambda k: (-float(w[z[k]].sum()), k))
        keep = z[v]
        i += 1
    winner = keep[0]
    return winner, top, float(w[winner] / den), 1 / den


def generate(net, abc, branches, reader, keys, rule, save):
    mode = rule.split("_")[1]
    net.enable(rule.startswith("adapted"))
    tally = Counter()
    results = []
    for start in range(0, len(keys), choice.BATCH):

        def check(i, step, room, row, obs):
            if i == 0 and start == 0 and step < 4:
                v = direct(row, abc, room, mode)
                assert v[:2] == obs[:2] and np.allclose(
                    v[2:], obs[2:], atol=1.0e-11, rtol=1.0e-9
                )
                tally["scalar"] += 1

        lines = [
            abc.read(reader.table.unpack(k)) for k in keys[start : start + choice.BATCH]
        ]
        responses = write.write(
            net, abc, branches, reader.ink, lines, mode, observe=check
        )
        for rec in responses:
            if rec["packet"]:
                rec["packet"] = save(rec["packet"])
            tally[rec["stop"]] += 1
            tally["marks"] += len(rec["actions"])
            tally["decisions"] += len(rec["trace"])
            tally["changed"] += sum(x[0] != x[1] for x in rec["trace"])
            rows = [x[0] for x in rec["trace"]]
            tally["composed"] += sum(len(abc.seeds[j]) > 1 for j in rows)
            tally["multi"] += sum(len(abc.paths[j]) > 1 for j in rows)
            results.append(rec)
        if start % 240 == 0:
            print(rule, start, len(keys), flush=True)
    assert len(results) == len(keys) and tally["scalar"] > 0
    return results, dict(tally)


def questions():
    view = s.prior("camera")
    reader = Input(s.old.inventory())
    cases = original.verify_inputs(view, reader)
    keys, requests, _ = original.plans(cases)
    doc = s.prior("outputs")
    assert doc["camera"] == s.ARCHIVES["camera"] and len(keys) == doc["issued"] == 1531
    assert requests == list(s.old.rows(doc, original.ADDRESS))
    return reader, cases, keys, requests


@torch.inference_mode()
def main(pin, reference):
    assert reference == s.ARCHIVES["browser"]
    t, b = s.begin(
        "outputs",
        *BINDINGS,
        c.check(s.path("choice"), pin),
        c.check(s.old.path("browser"), reference),
        s.old.path("outputs"),
        s.old.path("camera"),
        s.initial.path("inputs"),
        gpu=True,
    )
    sel = s.read("choice", pin)
    s.file(sel, choice.LABELS)
    fit = s.read("fit", sel["fit"])
    doc = s.read("bank", fit["bank"])
    abc = alphabet.Alphabet(c.read(s.file(doc, bank.FILE)))
    branches = write.Branches(abc.paths)
    reader, cases, keys, requests = questions()
    responses = {}
    counts = {}
    stats = {}
    board = s.earlier.energy.energy()
    start = perf_counter()
    net = choice.load(abc, fit)
    torch.cuda.synchronize()
    load_s = perf_counter() - start
    print("reopen", round(load_s, 3), flush=True)

    def render(f):
        with ZipFile(f, "w", compression=ZIP_STORED) as z:
            save, seen = original.original.packet_sink(z)
            for rule in choice.METHODS:
                tick = perf_counter()
                answers, obs = generate(net, abc, branches, reader, keys, rule, save)
                responses[rule] = answers
                torch.cuda.synchronize()
                counts[rule] = dict(seconds=perf_counter() - tick, **obs)
                print(rule, "complete", round(counts[rule]["seconds"], 3), flush=True)
            stats["packets"] = len(seen)

    def records():
        for i, key in enumerate(keys):
            yield dict(
                index=i, runs=key, answers={k: responses[k][i] for k in responses}
            )

    files = {
        INK: c.install(s.W / INK, render),
        ROWS: c.rows(s.W / ROWS, records()),
        ACCESS: c.rows(s.W / ACCESS, requests),
    }
    s.finish(
        "outputs",
        t,
        b,
        board=board,
        files=files,
        choice=pin,
        fit=sel["fit"],
        method=sel["method"],
        camera=s.ARCHIVES["camera"],
        previous=s.ARCHIVES["outputs"],
        bank=fit["bank"],
        weights=fit["terminal"],
        browser=reference,
        issued=len(keys),
        cases=len(cases),
        calls=len(requests),
        unread=sum(v["location"] is None for v in requests),
        measures=counts,
        load_s=load_s,
        batch=choice.BATCH,
        **stats,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
