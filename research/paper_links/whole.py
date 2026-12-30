"""Same three long articles, one typed pass with the fitted interaction score."""

import gc
import sys
from statistics import median
from time import perf_counter
from zipfile import ZipFile, ZIP_STORED
import torch
from research.printed_lines import whole as prior, delivery, study as ls
from equisymbol import paper_search as app, paper_interaction as link
from . import emit, study as s
from .study import c

FILES = "articles.zip"
LOG = "articles.jsonl.gz"
OLD = "3bf26ce55e9a58f480750b6b266ebd7e245098e3709c2468de716ce8704fb996"


def one(model, doc, text, sha):
    user = doc.engine.query(text)
    response = app.collect(link.ranked(doc, user, model))
    response.record.update(method="link", model=sha)
    return response


def main(pin):
    t, b = s.begin(
        "whole",
        *delivery.release(),
        *prior.SOURCES,
        ls.R / "whole.py",
        s.R / "whole.py",
        c.check(ls.path("whole"), OLD),
        c.check(s.path("check"), pin),
    )
    check = s.read("check", pin)
    assert check["verified"]
    native = s.read("result", check["result"])
    archive = s.read("read", s.read("seal", native["seal"])["read"])
    old = ls.read("whole", OLD)
    weights, sha = emit.models(archive["fit"])
    assert archive["weights"] == sha
    b.update(c.pins([weights, "equisymbol/paper_interaction.py", s.R / "emit.py"]))
    torch.set_num_threads(1)
    start = perf_counter()
    engine = app.Engine.load()
    model = link.restore(weights, sha)
    load = perf_counter() - start
    ledger = []
    items = []
    with ZipFile(s.W / FILES, "x", compression=ZIP_STORED) as z:
        store = prior.Repository(z)
        for (article, path), ref in zip(
            prior.original(), old["documents"], strict=True
        ):
            timer = perf_counter()
            doc = engine.open(path).paper
            initial = perf_counter() - timer
            meta = doc.meta
            assert meta["pages"] == ref["pages"] == article["pages"]
            assert [q["page"] for q in meta["sheets"]] == list(
                range(1, article["pages"] + 1)
            )
            for cur, oldkey in (
                ("fields", "regions"),
                ("lines", "lines"),
                ("marks", "marks"),
                ("lost", "lost"),
            ):
                assert meta[cur] == ref[oldkey]
            times = []
            for j, q in enumerate(article["prompts"]):
                tic = perf_counter()
                try:
                    env = one(model, doc, q, sha)
                except ValueError as exc:
                    record = None
                    error = str(exc)
                    elapsed = perf_counter() - tic
                else:
                    elapsed = perf_counter() - tic
                    record = store.add(env)
                    error = None
                times.append(elapsed)
                ledger.append(
                    dict(
                        source=article["digest"],
                        index=j,
                        question=c.digest(q),
                        kind="typed",
                        record=record,
                        error=error,
                        seconds=elapsed,
                    )
                )
            items.append(
                dict(
                    sha=article["digest"],
                    pages=meta["pages"],
                    regions=meta["fields"],
                    marks=meta["marks"],
                    lost=meta["lost"],
                    seconds=perf_counter() - timer,
                    index_seconds=initial,
                    median=median(times),
                    times=times,
                )
            )
            print(len(items), len(ledger), initial, median(times), flush=True)
            del doc
            gc.collect()
    assert len(ledger) == 24
    s.finish(
        "whole",
        t,
        b,
        weights=sha,
        parent=OLD,
        reader=pin,
        files={FILES: c.sha(s.W / FILES), LOG: c.rows(s.W / LOG, ledger)},
        documents=items,
        load_seconds=load,
        blobs=len(store.seen),
        bytes=store.size,
    )


if __name__ == "__main__":
    main(sys.argv[1])
