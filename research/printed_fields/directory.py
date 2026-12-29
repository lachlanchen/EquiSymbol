"""Build fresh visual observations for all three volumes without an entry list."""

from time import perf_counter
import sys

import numpy as np
import torch
from equisymbol.document_eye import field_directory as d, library
from research.train_stream_corpus import energy
from research.named_drawings.study import money
from . import study as f, train
from .study import c

FILES = [
    f.S / x
    for x in (
        "ctc_match.py",
        "ctc_match.cpp",
        "field_directory.py",
        "field_sight.py",
        "pages.py",
        "library.py",
        "runtime.py",
    )
] + [f.R / "directory.py", f.A / "method.md"]
PAGES = "queries_pages.gz"


def identifier(k):
    if k not in f.NAMES:
        raise ValueError("Not an enrolled book")
    return k + ".eqfields"


def fit(pin, device):
    sample = f.get("fit", pin)
    path = f.M / train.WEIGHTS
    assert str(path) == sample["path"]
    net = d.restore(path, sample["state"], device)
    assert sum(p.numel() for p in net.parameters()) == sample["parameters"]
    return net, sample


def positions(source):
    # Only the page id goes to the given-page control.
    for ordinal, row in enumerate(f.rows(source, f.FAMILIES)):
        assert row["id"] == ordinal
        yield dict(id=ordinal, edition=row["key"], page=row["page"])


def load(pin, k, source):
    seal = f.get("directory", pin)
    name = identifier(k)
    path = f.W / name
    assert seal["sources"] == source
    rec = seal["books"][k]
    return d.Directory.load(path, seal["files"][name], rec["pdf"], seal["state"])


def main(pin):
    t, bindings = f.begin(
        "directory", f.path("fit"), f.M / train.WEIGHTS, *FILES, gpu=True
    )
    torch.set_num_threads(1)
    start = energy([0])
    t0 = perf_counter()
    reader, sample = fit(pin, "cuda")
    source = f.get("sources", sample["sources"])
    d.kernel.compiled()
    ready = perf_counter() - t0
    reports = {}
    files = {}
    for k in f.NAMES:
        path = f.pdf(k)
        rec = source["books"][k]
        addr = rec["pdf"]
        c.check(path, addr)

        def note(n, count):
            if n % 100 == 0:
                print(k, n, count, flush=True)

        t0 = perf_counter()
        with library.pdf(library.source(path)) as doc:
            assert len(doc) == rec["book_pages"]
            item = d.index(reader, sample["state"], doc, addr, note)
        seconds = perf_counter() - t0
        assert len(item.details) == rec["book_pages"]
        name = identifier(k)
        out = f.W / name
        t0 = perf_counter()
        files[name] = c.install(out, item.write)
        saved = perf_counter()
        again = d.Directory.load(out, files[name], addr, sample["state"])
        restore = perf_counter() - saved
        assert item.fields == again.fields and item.details == again.details
        assert item.readings == again.readings
        assert np.array_equal(item.probs, again.probs)
        assert np.array_equal(item.self_mass, again.self_mass)
        reports[k] = dict(
            pdf=addr,
            rendered=len(item.details),
            fields=len(item.fields),
            pages=sum(bool(row) for row in item.by_page),
            linked=sum(i.tag is not None for i in item.fields),
            uncertain_empty=sum(not x for x in item.readings),
            positive_norms=int((item.self_mass > 0).sum()),
            bytes=out.stat().st_size,
            indexing_s=seconds,
            saving_s=saved - t0,
            restore_s=restore,
        )
        c.check(path, addr)
        print(k, reports[k], flush=True)
        del again, item
    assert sum(x["rendered"] for x in reports.values()) == 1895
    end = energy([0])
    files[PAGES] = c.rows(f.W / PAGES, positions(source))
    f.publish(
        "directory",
        t,
        bindings,
        files=files,
        books=reports,
        fit=pin,
        state=sample["state"],
        sources=sample["sources"],
        model_ready_s=ready,
        samples=[start, end],
        joules=money(start, end),
        device=torch.cuda.get_device_name(),
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
