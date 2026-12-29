"""Release the complete physical readings, without reference access."""

from collections import Counter
from time import perf_counter
import sys

import numpy as np
import torch
from safetensors.torch import load

from equisymbol import cross_page as net, cross_reader as app
from equisymbol.reading_on import routes
from research.reading_navigation import pickup
from . import panels, study as s, fit_data as f, fit
from .study import c, nav

SHARED = [
    s.R / "write.py",
    s.R / "panels.py",
    s.R / "fit.py",
    *f.SHARED,
    nav.R / "pickup.py",
    nav.R / "collection.py",
    "equisymbol/cross_reader.py",
    nav.o.S / "routes.py",
]
PREVIOUS = "112fff7f27c38853ba3b34aee02a31c2ca088aa95a4beb448cdb15463cbb0745"


def clock():
    torch.cuda.synchronize()
    return perf_counter()


def store(d, key, data):
    assert np.isfinite(data).all()
    d[key] = c.install(s.W / key, lambda file: np.save(file, data, allow_pickle=False))


def routes_for(matrix):
    return {
        name: matrix.address(name) for name in ("chosen", "raw", "certain", "overlap")
    }


def native(room, judge, q, sources):
    pages = [sources.ink(p) for p in q.pages]
    query = sources.ink(q.question)
    other = sources.ink(q.other)
    kwargs = dict(single=q.reference is not None, archive=True)
    tick = clock()
    matrix = app.compare(room, judge, pages, query, **kwargs)
    address = routes_for(matrix)
    normal = clock()
    exchange = app.compare(room, judge, pages, other, **kwargs)
    address["exchange"] = exchange.address()
    changed = clock()
    result = dict(
        options=matrix.records(),
        swap=exchange.records(),
        seconds=normal - tick,
        exchange_s=changed - normal,
    )
    if q.reference is not None:
        # A true one-page call, then unmodified inference on the pictured source.
        p = pages[q.reference]
        alone = app.compare(room, judge, [p], query, **kwargs)
        ids, basis, _ = room.extend([(p, query)])
        pg, qq = ids[0]
        start, end, mass = room.reader.language.passage(basis[pg], basis[qq])
        result["single"] = alone.records()[0]
        result["native"] = dict(start=int(start), end=int(end), score=float(mass))
        for name, v in (("alone", result["single"]), ("original", result["native"])):
            address[name] = dict(
                page=q.reference,
                start=v["start"],
                end=v["end"],
                score=v["raw"] if name == "alone" else v["score"],
            )
    return result, address, matrix.endpoints, exchange.endpoints


def prior(reader, room, corpus, q):
    lines, offsets = q.navigation()
    passages = [corpus.ink(p) for p in lines]
    query = corpus.ink(q.question)
    start = clock()
    location, raw = routes.read(room, reader, passages, query)
    stop = clock()
    m = raw.left.shape[1]
    ledger = np.zeros((len(lines), 449), np.float32)
    ledger[:, 0] = raw.value
    ledger[:, 1 : m + 1] = raw.left
    ledger[:, 225 : 225 + m] = raw.right
    i, a = offsets[location["window"]]
    address = dict(
        page=i,
        start=a + location["start"],
        end=a + location["end"],
        score=location["log_joint"],
    )
    return (
        dict(seconds=stop - start, location=location, pages=len(lines)),
        address,
        ledger,
    )


@torch.inference_mode()
def run(d, pin, corpus):
    t = clock()
    base = f.original.base()
    judge = net.Judge().install(load(s.file(d, fit.STATE).read_bytes())).to(base.device)
    assert sum(p.numel() for p in judge.parameters()) == d["parameters"]
    old, model = pickup.load(nav.read("predict", pin))
    assert torch.equal(old.basis, base.basis) and np.array_equal(old.table, base.table)
    loaded = clock()
    files = {}
    forecast = []
    output = []
    ends = []
    choices = []
    counts = Counter()
    times = Counter()
    for i, q in enumerate(corpus.items):
        row = corpus.confirmation(q)
        saved, picks, local, reversed_end = native(base, judge, q, corpus)
        ends.extend(local)
        ends.extend(reversed_end)
        previous, picks["navigate"], raw = prior(model, old, corpus, q)
        choices.append(raw)
        times["reader"] += saved["seconds"]
        times["donor"] += saved["exchange_s"]
        times["navigate"] += previous["seconds"]
        counts[q.panel] += 1
        counts["pages"] += len(local)
        counts["nav_calls"] += len(raw)
        for name, record in picks.items():
            ans = q.source(record)
            assert 0 < len(ans) <= (48 if name == "navigate" else 128)
            record.update(stop="interval", display=c.digest(corpus.ink(ans)))
        output.append(dict(row, picks=picks))
        forecast.append(dict(q.receipt(), **saved, previous=previous))
        if i % 160 == 0:
            print(i, q.panel, counts["pages"], round(clock() - loaded, 2), flush=True)
    decided = clock()
    assert len(ends) == 2 * counts["pages"]
    store(files, "endpoints.npy", np.concatenate(ends, axis=0))
    store(files, "navigation.npy", np.concatenate(choices, axis=0))
    store(files, "prior_width.npy", model.length.detach().cpu().numpy().copy())
    files["rank.gz"] = c.rows(s.W / "rank.gz", forecast)
    files["issued.gz"] = c.rows(s.W / "issued.gz", output)
    return dict(
        files=files,
        calls=counts,
        times=times,
        setup=loaded - t,
        decisions=decided - loaded,
        answers=sum(len(row["picks"]) for row in output),
        shared_projection=True,
    )


def main(pin, baseline):
    assert baseline == PREVIOUS
    t, b = s.begin("write", s.path("fit"), nav.path("predict"), *SHARED, gpu=True)
    d = s.read("fit", pin)
    assert d["restored"] and d["seed"] == s.SEED
    corpus = panels.Corpus(d["reserve"])
    initial = f.start()
    report = run(d, baseline, corpus)
    board = f.stop(initial)
    s.publish(
        "write",
        t,
        b,
        fit=pin,
        predict=baseline,
        reserve=d["reserve"],
        board=board,
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
