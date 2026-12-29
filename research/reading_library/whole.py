"""Index the rendered book, then repeat every search from the small directory."""

from time import perf_counter
import sys

import numpy as np
import torch

from equisymbol.document_eye import library, runtime, index as ix
from research.document_eye import package
from research.document_eye.study import s
from . import study as b, editions as ed, questions as q, fit, search
from .study import c, z

LISTS = "books-rank.gz"


def targets(key, headings, prompts):
    for kind, items in (("entry", headings), ("question", prompts)):
        for i, r in enumerate(items):
            if r["edition"] == key:
                yield kind, i, r["head" if kind == "entry" else "question"]


def query(volume, model, value):
    tic = perf_counter()
    scan = model.question(value)
    feats, work = volume.index.features(scan.view.marks)
    scores = ix.alternatives(feats, volume.models)
    order = {k: (ix.rank(v) + 1).tolist() for k, v in scores.items()}
    ties = {k: int((v == v.max()).sum()) for k, v in scores.items()}
    return dict(
        question=scan.key,
        rank=order,
        ties=ties,
        selected=volume.identities[order["full"][0] - 1],
        seconds=perf_counter() - tic,
        work=work,
    )


def book_check(key, model, headings, prompts, info):
    file = ed.book(key)
    name = key + ".eqbook"
    path = b.W / name
    assert not path.exists()
    start = search.now()
    source = library.Volume.open(model, file, cache=path)
    opened = search.now()
    assert (
        source.method == "full"
        and not source.directory["restored"]
        and source.directory["source_sha256"] == info["sha256"]
    )
    assert len(source.identities) == info["pages"]
    saved = library.Volume.open(model, file, cache=path)
    ready = search.now()
    assert (
        saved.directory["restored"]
        and source.pin == saved.pin
        and source.identities == saved.identities
        and source.directory["directory_sha256"] == saved.directory["directory_sha256"]
    )
    for k in ("end", "offsets", "codes"):
        assert np.array_equal(getattr(source.index, k), getattr(saved.index, k))
    rows = []
    for k, i, value in targets(key, headings, prompts):
        a = query(source, model, value)
        copy = query(saved, model, value)
        assert all(a[n] == copy[n] for n in a if n != "seconds")
        rows.append(
            dict(edition=key, kind=k, index=i, restored_seconds=copy["seconds"], **a)
        )
    assert len(rows) == info.get("addresses", 0) + 8
    # Pixel checks do not need the writer. Check each distinct top page for
    # every query after selection, by reopening the actual supplied volume.
    selected = {r["rank"]["full"][0] for r in rows}
    searched = search.now()
    for j in sorted(selected):
        assert saved.page(j - 1).key == saved.identities[j - 1]
    done = search.now()
    status = dict(
        source=info["sha256"],
        pages=info["pages"],
        reader=model.stamp,
        ranker=source.pin,
        restored=True,
        sites=int(source.index.sizes.sum()),
        events=len(source.index.codes),
        clipped=source.directory["clipped"],
        observation_bytes=source.directory["original_bytes"],
        directory_bytes=path.stat().st_size,
        selected_pages=len(selected),
        searches=len(rows),
        first_seconds=opened - start,
        restore_seconds=ready - opened,
        search_and_replay_seconds=searched - ready,
        query=search.summary(rows),
        reopen_selected_seconds=done - searched,
    )
    return status, rows, {name: c.sha(path)}


def main(fit_pin, question_pin):
    tick, bound = ed.begin(
        "books",
        b.R / "questions.py",
        b.R / "whole.py",
        b.R / "fit.py",
        b.R / "search.py",
        b.S / "library.py",
        b.S / "volume_store.py",
        b.path("questions"),
        b.path("editions"),
        b.path("fit"),
        z.path("package"),
        *package.contract(),
        gpu=True,
    )
    values = b.read("fit", fit_pin)
    packet = b.read("questions", question_pin)
    inventory = b.read("editions", packet["editions"])
    prompts = list(b.rows(packet, q.ASK))
    headings = list(b.rows(inventory, ed.HEADINGS))
    record = z.read("package", values["package"])
    torch.set_float32_matmul_precision("highest")
    energy = s.energy()
    model = runtime.Reader.load(pin=record["files"][runtime.NAME], device="cuda")
    items = {}
    data = []
    files = {}
    for k in ed.ALL:
        result, rows, assets = book_check(
            k, model, headings, prompts, inventory["books"][k]
        )
        assert result["ranker"] == values["files"][fit.MODELS]
        files.update(assets)
        data.extend(rows)
        items[k] = result
        print(
            k,
            result["pages"],
            result["sites"],
            "marks",
            result["searches"],
            "searches",
            round(result["first_seconds"], 2),
            "seconds",
            flush=True,
        )
    assert len(data) == 456
    files[LISTS] = c.rows(b.W / LISTS, data)
    assert list(c.consume(b.W / LISTS, files[LISTS])) == data
    b.publish(
        "books",
        tick,
        bound,
        files=files,
        questions=question_pin,
        fit=fit_pin,
        reader=model.stamp,
        peak_cuda=torch.cuda.max_memory_allocated(),
        volumes=items,
        searches=len(data),
        measured=s.measure(energy),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
