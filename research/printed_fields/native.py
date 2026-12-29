"""Compare three readings of the same candidates. No access to test labels."""

from collections import Counter
from functools import lru_cache
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys

import torch
from equisymbol.document_eye import field_directory as d, library, pages
from . import study as f, directory
from .study import c

OUTPUTS = "native.gz"
MEDIA = "copies.zip"
FILES = "packets.json"
LAW = "laws.zip"
SCOPES = ("book", "given")
STAGE = "native"


def queries(source, record):
    addresses = f.rows(record, directory.PAGES)
    for i, r in enumerate(f.rows(source, f.INPUTS)):
        key = addresses[r["id"]]
        if i != r["i"] or key["id"] != r["id"] or key["edition"] != r["edition"]:
            raise ValueError("Damaged request")
        yield {
            k: r[k] for k in ["i", "id", "edition", "sha", "task", "face", "rgb"]
        } | {"supplied": key["page"]}


def read_image(assets, task):
    blob = assets.read(task["sha"] + ".png")
    im = pages.photo(blob)
    if c.digest(blob) != task["sha"] or pages.identity(im) != task["rgb"]:
        raise ValueError("Different question picture")
    return blob


def safe(zipfile, name, data):
    zipfile.writestr(ZipInfo(name), data)


def issue(lookup, model, spot, ready, case, key, packets, images):
    if spot.index is None:
        return dict(packet=None, stop="empty", status="no_match")
    loc = lookup.fields[spot.index]
    code = f'{key}/{case["task"]}/{spot.index}'
    if code not in packets:
        started = perf_counter()
        view = ready(loc.sheet)
        field, raw = d.collect(model, view, loc, case["task"])
        for k, blob in raw.items():
            safe(images, code + "/" + k, blob)
        packets[code] = dict(
            data=field,
            index=spot.index,
            edition=key,
            task=case["task"],
            seconds=perf_counter() - started,
        )
    info = packets[code]["data"]
    answer = info["tag"]["text"] if info["tag"] else None
    complete = case["task"] == "entry" or answer is not None
    return dict(
        packet=code,
        stop="complete" if complete else "empty",
        status="ready" if complete else "no_label",
        value=answer,
    )


def evaluate(doc, book, key, net, images, requests, laws, cases, rows, packets):
    @lru_cache(maxsize=8)
    def open_page(n):
        picture = library.render(doc, n - 1)
        if pages.identity(picture) != book.details[n - 1]["rgb"]:
            raise ValueError("New rendering since the observation")
        return picture

    try:
        for item in cases:
            if item["edition"] != key:
                continue
            t0 = perf_counter()
            query = d.Request.take(net, read_image(requests, item))
            t1 = perf_counter()
            assert query.key()["rgb"] == item["rgb"]
            safe(laws, f'{item["i"]}.bin', query.law.tobytes())
            modes = {}
            for scope, n in zip(SCOPES, (None, item["supplied"]), strict=True):
                t = perf_counter()
                chosen, scores = book.ask(query, n, d.METHODS, trace=True)
                elapsed = perf_counter() - t
                results = {}
                for name, pick in chosen.items():
                    base = book.record(query, pick)
                    base.pop("request")
                    issued = issue(
                        book, net, pick, open_page, item, key, packets, images
                    )
                    results[name] = base | issued
                modes[scope] = dict(arms=results, selection_s=elapsed, table=scores)
            rows.append(
                dict(source=item, request=query.key(), view_s=t1 - t0, routes=modes)
            )
            if len(rows) % 64 == 0:
                print("requests", len(rows), len(packets), flush=True)
    finally:
        open_page.cache_clear()


def main(pin):
    t, bind = f.begin(STAGE, f.path("directory"), f.R / "native.py", *directory.FILES)
    torch.set_num_threads(1)
    record = f.get("directory", pin)
    net, fit = directory.fit(record["fit"], "cpu")
    assert record["state"] == fit["state"]
    source = f.get("sources", record["sources"])
    cases = list(queries(source, record))
    packets = {}
    rows = []
    timing = {}

    def run(arc, qs):
        with ZipFile(arc, "w") as images, ZipFile(qs, "w") as laws, ZipFile(
            f.private(source, f.VIEWS)
        ) as requests:
            for key in f.NAMES:
                start = perf_counter()
                book = directory.load(pin, key, record["sources"])
                path = c.check(f.pdf(key), book.pdf)
                with library.pdf(library.source(path)) as doc:
                    loaded = perf_counter()
                    evaluate(
                        doc,
                        book,
                        key,
                        net,
                        images,
                        requests,
                        laws,
                        cases,
                        rows,
                        packets,
                    )
                timing[key] = dict(
                    load_s=loaded - start, serve_s=perf_counter() - loaded
                )
                del book

    saved = {}

    def write_images(out):
        saved[LAW] = c.install(f.W / LAW, lambda fs: run(out, fs))

    saved[MEDIA] = c.install(f.W / MEDIA, write_images)
    assert len(rows) == len(cases) == source["questions"]
    assert [r["source"] for r in rows] == cases
    saved[FILES] = c.save(f.W / FILES, packets)
    saved[OUTPUTS] = c.rows(f.W / OUTPUTS, rows)
    statuses = Counter(
        a["status"]
        for r in rows
        for route in r["routes"].values()
        for a in route["arms"].values()
    )
    assert sum(statuses.values()) == len(rows) * len(SCOPES) * len(d.METHODS)
    f.publish(
        STAGE,
        t,
        bind,
        directory=pin,
        sources=record["sources"],
        state=record["state"],
        questions=len(cases),
        decisions=sum(statuses.values()),
        packets=len(packets),
        timing=timing,
        files=saved,
        status=dict(statuses),
        unique_field_s=sum(s["seconds"] for s in packets.values()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
