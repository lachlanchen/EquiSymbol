"""Return all visual and conventional controls for two splits before opening either label bank."""

from __future__ import annotations
from collections import Counter
from dataclasses import asdict
import resource
from time import perf_counter
import sys
import os

import fitz
import numpy as np
import torch

from radial.ilm import address, ink
from radial.ilm.language import Input
from radial.ilm.paper import scan_image
from research import ilm_book_training as plan
from research import ilm_book_controls as raw
from research import ilm_book_ocr as ocr
from research.ilm_book_addresses import (
    AYTO,
    HOME,
    CACHE,
    PREPARE,
    roster,
    read,
    write,
    sha,
    check,
    pack,
    unpack,
    bounds,
    commit,
    digest,
    resources,
    render,
)
from research.ilm_book_inputs import stage, queries, excluded


COHORT = ("dev", "test")
FACES = ("ordinary", "serif")
METHODS = (*plan.FITS, *(t + "-blind" for t in plan.FITS), "raw", "ocr")
PROGRAMS = (
    "radial/ilm/address.py",
    "radial/ilm/locate.py",
    "radial/stream_folio.py",
    "radial/stream_scroll.py",
    "radial/stream_scroll_input.py",
    "research/ilm_book_controls.py",
    "research/ilm_book_ocr.py",
    "research/emit_book_point.py",
    "tests/test_book_point_controls.py",
    "tests/test_ilm_locate.py",
    "tests/test_book_point_release.py",
    "research/check_book_point.py",
)
FREEZE = HOME / "freeze.json"
STORE = CACHE / "predictions"


def begin():
    t = perf_counter()
    check(not os.environ.get("CUDA_VISIBLE_DEVICES"), "CPU only")
    torch.set_num_threads(1)
    stage()
    record = resources()
    check(
        record["max"] <= 5 << 30 and record["swap.max"] == 0 and len(os.sched_getaffinity(0)) == 1,
        "resource admission",
    )
    return t


def cost(start):
    usage = resources()
    check(
        usage["peak"] <= 5 << 30 and usage["swap.peak"] == 0 and perf_counter() - start < 10800,
        "resource accounting",
    )
    return dict(
        seconds=perf_counter() - start,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **usage,
    )


def authenticate(reg, terminals):
    check(len(terminals) == len(plan.FITS) and sha(plan.REG) == reg, "require all models")
    config = read(plan.REG)
    check(config == plan.manifest(config["ledger"]), "changed course")
    cards = {}
    for k, pin in zip(plan.FITS, terminals, strict=True):
        weights = plan.confirm(reg, k, pin)
        cards[k] = dict(receipt=pin, weights=sha(weights))
    return dict(
        cards=cards,
        registration=reg,
        programs={p: sha(p) for p in PROGRAMS},
        conventional=ocr.operator(),
    )


def emitted(pin):
    check(pin and sha(FREEZE) == pin, "independent production commitment")
    release = read(FREEZE)
    expected = release["bindings"]
    pins = [expected["cards"][m]["receipt"] for m in plan.FITS]
    check(expected == authenticate(expected["registration"], pins), "bindings")
    check(release["methods"] == list(METHODS) and release["faces"] == list(FACES), "protocol choices")
    size = read(PREPARE)["counts"]
    allports = {}
    for label in COHORT:
        log = release["splits"][label]
        records = log["pages"]
        check(
            len(records) == size[label]["pages"] == len({r["page"] for r in records}), "unreported page"
        )
        check(
            sum(r["questions"] for r in records) == 2 * len(FACES) * size[label]["questions"],
            "all requests",
        )
        for row in records:
            path = STORE / f"{row['page']}.jsonl.gz"
            other = STORE / f"{row['page']}.tsv"
            check(sha(path) == row["replies"] and sha(other) == row["ocr"], "broken physical closure")
            n = 0
            for item in unpack(path):
                check(set(item["arms"]) == set(METHODS), "arm completion")
                n += 1
            check(n == row["questions"], "missing responses")
            allports[row["page"]] = path
    return release, allports


def model_outputs(net, x, lines, q, lens, suppress, times=None):
    then = perf_counter()
    winners, best, no = address.scores(net, x, lines, q, lens, suppress=suppress)
    if times is not None:
        times.append(perf_counter() - then)
    return [
        dict(index=i.tolist(), posterior=p.tolist(), absent=a.tolist())
        for i, p, a in zip(winners, best, no, strict=True)
    ]


def crop(tape, boxes, lines, idx):
    if idx == -2:
        return None
    where = address.point.decode(int(idx))
    i, width = where
    check(i + width <= len(tape) and lines[i] == lines[i + width - 1], "forbidden multi-line")
    item = ink.lift(tape, i, width)
    check(item.copy.apply(tape).visual == item.visual, "changed lift")
    rect = bounds(boxes[i : i + width].tolist())
    return dict(
        start=i,
        width=width,
        box=list(rect),
        packet=item.copy.packet.hex(),
        visual=item.visual.fingerprint,
    )


def conventional(words, head, image):
    pieces = []
    for region in ocr.find(words, head):
        pieces.append(
            None
            if region is None
            else dict(box=list(region), pixel=digest(image.crop(region).tobytes()))
        )
    return dict(parts=pieces)


def picture_report(cases, x, lines, requests, modelset, tally, geometry, threshold, swaps):
    report = []
    query = requests["query"]
    lens = requests["length"]
    n = len(cases)
    for fi, face in enumerate(FACES):
        keys = query[:, fi]
        modes = {}
        for model, net in modelset.items():
            for blind in (False, True):
                tag = model + ("-blind" if blind else "")
                measurements = []
                modes[tag] = []
                for i in range(0, len(keys), 4):
                    rows = model_outputs(
                        net, x, lines, keys[i : i + 4], lens[i : i + 4], blind, measurements
                    )
                    modes[tag].extend(rows)
                tally[tag] += sum(measurements)
        if swaps:
            # Rotate within a complete group, preserving tensor layout and all other rows.
            pivot = next((j for j in range(n) if cases[j]["donor"] is not None), None)
            check(pivot is not None and pivot == 0, "control source")
            alternative = next(i for i, r in enumerate(cases) if r["id"] == cases[pivot]["donor"])
            check(alternative == 1, "first pair")
            order = list(range(min(4, len(keys))))
            order[:2] = [1, 0]
            for model, net in modelset.items():
                for blind in (False, True):
                    tag = model + ("-blind" if blind else "")
                    again = model_outputs(net, x, lines, keys[order], lens[order], blind)
                    check(
                        all(
                            a["index"] == modes[tag][j]["index"]
                            for a, j in zip(again, order, strict=True)
                        ),
                        "unstable permuted batch",
                    )
        start = perf_counter()
        modes["raw"] = [
            dict(index=list(v) if p >= threshold else [-2, -2], similarity=p)
            for v, p in geometry.rank(x, lines, keys, lens)
        ]
        tally["raw"] += perf_counter() - start
        for i in range(2 * n):
            report.append((face, i, {k: v[i] for k, v in modes.items()}))
    return report


def evaluate(page, row, doc, modelset, layer, g, threshold, tally, first):
    leaf = page["pdf_page"]
    check(row["page"] == leaf and page["source"] == row["source"], "page")
    then = perf_counter()
    original = doc[leaf - 1]
    image = render(original, page)
    tally["render"] += perf_counter() - then
    then = perf_counter()
    picture = scan_image(image.convert("RGBA"))
    visual, features, lines, boxes = ink.features(picture)
    tally["measure"] += perf_counter() - then
    check(visual.fingerprint == row["visual"]["phase"], "source ink")
    blocked = excluded(original)
    check(commit(sorted(blocked)) == row["selection"], "selection")
    with np.load(plan.data_path(row), allow_pickle=False) as f:
        check(
            "answers" not in f.files
            and np.array_equal(f["phase"], features)
            and np.array_equal(f["phase_lines"], lines)
            and np.array_equal(f["phase_boxes"], boxes),
            "source-only field",
        )
        pages, j, maphead = layer["sources"]
        requests, meta, hashes = queries(layer["press"], pages, j, blocked)
        check(
            row["cases"] == meta
            and commit(hashes) == row["questions"]
            and all(np.array_equal(v, f[k]) for k, v in requests.items()),
            "physical requests",
        )
    output = picture_report(meta, features, lines, requests, modelset, tally, g, threshold, first)
    then = perf_counter()
    optical = ocr.predict(image)
    seen = ocr.lines(optical, image.size)
    tally["ocr"] += perf_counter() - then
    other = STORE / f"{leaf}.tsv"
    path = STORE / f"{leaf}.jsonl.gz"
    with other.open("xb") as file:
        file.write(optical)
    outputs = []
    n = len(meta)
    cache = {}
    pieces = {}
    for face, i, modes in output:
        for tag, measure in modes.items():
            ans = []
            for idx in measure["index"]:
                if idx not in cache:
                    begin = perf_counter()
                    cache[idx] = crop(visual, boxes, lines, idx)
                    tally["lift_unique"] += perf_counter() - begin
                ans.append(cache[idx])
            measure["parts"] = ans
        query = meta[i % n]["id" if i < n else "alternative"]
        if query not in pieces:
            when = perf_counter()
            pieces[query] = conventional(seen, maphead[query], image)
            tally["ocr_readout"] += perf_counter() - when
        modes["ocr"] = pieces[query]
        outputs.append(
            dict(
                id=meta[i % n]["id"],
                query=query,
                face=face,
                visual=hashes[i][FACES.index(face)],
                positive=i < n,
                arms=modes,
            )
        )
    pack(path, outputs)
    return dict(
        page=leaf,
        source=row["source"],
        visual=visual.fingerprint,
        answers=len(outputs) * len(METHODS),
        questions=len(outputs),
        replies=sha(path),
        ocr=sha(other),
        explicit_swap=first,
    )


def main(pin, *terminals):
    start = begin()
    check(not FREEZE.exists(), "emissions already sealed")
    bindings = authenticate(pin, terminals)
    data = plan.inputs(read(plan.REG)["ledger"])
    tally = Counter()
    press = Input("trained")
    begin_load = perf_counter()
    models = {
        k: address.Reader.load(
            plan.paths(k)[1] / "weights.safetensors", bindings["cards"][k]["weights"]
        ).model
        for k in plan.FITS
    }
    tally["restore_three"] += perf_counter() - begin_load
    when = perf_counter()
    geom, threshold, hits = raw.fit(plan.fit_pages(data))
    tally["calibration"] += perf_counter() - when
    print("calibrated", geom, threshold, hits, tally, flush=True)
    STORE.mkdir(exist_ok=False)
    splits = {}
    with fitz.open(AYTO) as doc:
        for split in COHORT:
            pages = roster(sha(PREPARE), split)
            heads = {p["id"]: p["head"] for leaf in pages for p in leaf["entries"]}
            items = []
            measuring = [q for q in data["pages"] if q["part"] == split]
            for j, (page, row) in enumerate(zip(pages, measuring, strict=True)):
                result = evaluate(
                    page,
                    row,
                    doc,
                    models,
                    dict(press=press, sources=(pages, j, heads)),
                    geom,
                    threshold,
                    tally,
                    j == 0,
                )
                items.append(result)
                print(split, j, result["questions"], round(perf_counter() - start, 2), flush=True)
            splits[split] = dict(pages=items, actions=sum(p["answers"] for p in items))
    check(authenticate(pin, terminals) == bindings, "state drift")
    write(
        FREEZE,
        dict(
            bindings=bindings,
            splits=splits,
            methods=METHODS,
            faces=FACES,
            raw=dict(**asdict(geom), threshold=threshold, correct_presence=hits),
            seconds=tally,
            cost=cost(start),
        ),
    )
    print(sha(FREEZE), round(perf_counter() - start, 2))


if __name__ == "__main__":
    main(*sys.argv[1:])
