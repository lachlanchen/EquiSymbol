"""Capture every selected picture before reading any reference text or coordinates."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
import math
import os
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_STORED

import numpy as np
import torch
from equisymbol import located as api, located_load as engine
from equisymbol.visible_reply import Carrier
from radial.stream_selection_base import lexicon
from . import release, sources, collect as c, population as p

DATASETS = ("diagnostic", "validation")
ARMS = tuple(release.tr.LEARN)
VIEWS = c.t.MODES
FILES = (
    "research/visual_localization/capture.py",
    "research/visual_localization/release.py",
    "research/visual_localization/sources.py",
    "equisymbol/visible_reply.py",
    "radial/stream_exchange.py",
    "radial/stream_selection_base.py",
    "radial/stream_tape.py",
    "radial/stream_factor_code.py",
)
FREEZE = p.PUB / "freeze.json"


def paths(split):
    if split not in DATASETS:
        raise ValueError("Evaluation split")
    return (
        p.PUB / (split + ".json"),
        p.LOCAL / (split + ".jsonl.gz"),
        p.LOCAL / (split + ".zip"),
    )


def bind(pin):
    release.check(pin)
    return dict(
        models=pin,
        index=c.SOURCE,
        method=c.METHOD,
        sources=p.PINS,
        code={f: p.sha(f) for f in FILES},
        views=list(VIEWS),
        arms=list(ARMS),
        font=p.sha(c.t.FONT),
    )


def samples(split):
    if split == "validation":
        rows = sources.validation()
        _, pages = p.enroll.originals(p.PINS["validation"])
        for r in rows:
            yield r, pages[r["page"]]
    elif split == "diagnostic":
        groups, diag, addresses = sources.verify(c.SOURCE)
        del groups
        yield from sources.scans(diag, addresses)
    else:
        raise ValueError("Unknown split")


def digest(data):
    return sha256(data).hexdigest()


class Archive:
    """One member per distinct byte string. All packets verified by the receiving endpoint."""

    def __init__(self, file, writing, joint):
        self.z = ZipFile(file, "x" if writing else "r", compression=ZIP_STORED)
        self.writing = writing
        self.seen = set()
        self.joint = joint

    def __enter__(self):
        return self

    def __exit__(self, error, *args):
        try:
            names = self.z.namelist()
            if not error and (len(names) != len(self.seen) or self.seen != set(names)):
                raise ValueError("Unused or duplicate reply")
        finally:
            self.z.close()

    def add(self, data, suffix):
        if not self.writing:
            raise TypeError("Read only")
        key = digest(data) + suffix
        if key not in self.seen:
            self.z.writestr(key, data)
        self.seen.add(key)
        return key

    def get(self, key):
        raw = self.z.read(key)
        if digest(raw) != key.split(".")[0]:
            raise ValueError("Packet checksum")
        self.seen.add(key)
        return raw

    def export(self, folio):
        if not len(folio):
            return None
        reply = Carrier.make(self.joint, folio)
        return dict(
            packet=self.add(reply.payload, ".eqg"),
            identity=folio.fingerprint,
            cells=len(folio),
            unencoded=len(reply.unidentified),
            addresses=len(reply.addresses),
        )

    def receive(self, ref):
        if ref is None:
            return api.Folio(())
        value = Carrier.receive(self.joint, self.get(ref["packet"]))
        if (
            value.ink.fingerprint != ref["identity"]
            or len(value.ink) != ref["cells"]
            or len(value.unidentified) != ref["unencoded"]
            or len(value.addresses) != ref["addresses"]
            or value.corrections
        ):
            raise ValueError("Transport changed glyphs")
        return value.ink


def save_answer(archive, match, reply):
    return dict(
        start=None if match is None else match.start,
        end=None if match is None else match.end,
        log_mass=None if match is None else match.log_mass,
        status="empty" if match is None else "selected",
        original=archive.export(reply.original),
        divided=archive.export(reply.divided),
        reading=archive.export(reply.reading),
        owner=list(reply.owner),
        uncertain=list(reply.uncertain),
        crops=[list(box) for box in reply.coordinates],
        spelling=reply.spelling(),
        text=reply.text(),
    )


def collect(r, raw, reader, archive):
    if r["encoded"] != digest(raw):
        raise ValueError("Source JPEG or PNG changed")
    start = perf_counter()
    error = None
    try:
        page = reader.open(raw)
    except OverflowError as exc:
        error = str(exc)
        page = None
    if page is not None:
        meta = page.proposals
        assert page.binding == r["encoded"]
        size = list(page.optical.shape)
        original = api.px.fingerprint(page.optical)
        boxes = meta.boxes.tolist()
        lines = meta.lines.tolist()
        scores = meta.scores.tolist()
    else:
        image = api.px.picture(raw)
        original = api.px.fingerprint(image)
        size = list(image.shape)
        boxes, lines, scores = [], [], []
    if "size" in r and (size != r["size"] or original != r["pixels"]):
        raise ValueError("Diagnostic pixels")
    elapsed = perf_counter() - start
    readings = []
    for item in r["queries"]:
        text = item["question"]
        printout = c.t.typeset(text)
        stamp = archive.add(printout, ".png")
        results = {}
        clocks = {}
        for view, query in zip(VIEWS, (text, printout), strict=True):
            begin = perf_counter()
            choices = (
                reader.select(page, query) if page is not None else dict.fromkeys(ARMS)
            )
            end = perf_counter()
            assert set(choices) == set(ARMS)
            outputs = {}
            # Every reader chooses first. No spelling, code or return state is
            # ever passed into select(), including on a later question.
            for arm, choice in choices.items():
                if choice is None and boxes:
                    raise ValueError("Suppressed selection")
                if choice is None:
                    reply = api.Words(
                        api.Folio(()), api.Folio(()), api.Folio(()), (), (), (), ()
                    )
                else:
                    reply = reader.output(page, choice)
                outputs[arm] = (choice, reply)
            after = perf_counter()
            results[view] = {
                arm: save_answer(archive, *pair) for arm, pair in outputs.items()
            }
            clocks[view] = dict(
                select=end - begin, output=after - end, archive=perf_counter() - after
            )
        readings.append(
            dict(
                id=item["id"],
                question=digest(text.encode()),
                print=stamp,
                results=results,
                seconds=clocks,
            )
        )
    return dict(
        index=r["index"],
        page=r["page"],
        document=r["document"],
        source=r["encoded"],
        pixels=original,
        size=size,
        boxes=boxes,
        lines=lines,
        scores=scores,
        error=error,
        prefix_seconds=elapsed,
        queries=readings,
    )


def check_answer(archive, im, boxes, answer):
    # Reconstruct the last-stage spelling directly from the saved working ink.
    original = archive.receive(answer["original"])
    parts = archive.receive(answer["divided"])
    reading = archive.receive(answer["reading"])
    a, b = answer["start"], answer["end"]
    if not len(boxes):
        assert (
            answer["status"] == "empty"
            and a is None
            and b is None
            and answer["log_mass"] is None
        )
        assert not len(parts) and not len(reading) and not len(original)
        assert not any(
            answer[k] for k in ("owner", "uncertain", "spelling", "text", "crops")
        )
        return
    assert (
        answer["status"] == "selected"
        and 0 <= a < b <= len(boxes)
        and b - a <= api.ip.LENGTHS
    )
    assert math.isfinite(answer["log_mass"]) and answer["log_mass"] <= 1e-5
    assert original == api.original(im, boxes[a:b])
    coords = answer["crops"]
    assert parts == api.original(im, coords)
    owners = answer["owner"]
    assert (
        sorted(set(owners)) == list(range(b - a))
        and sorted(owners) == owners
        and len(owners) == len(parts)
    )
    assert len(reading) == len(parts) + len(original) - 1
    uncertain = answer["uncertain"]
    assert sorted(set(uncertain)) == uncertain and all(
        0 <= i < len(reading) for i in uncertain
    )
    prev = -1
    for i, (word, clip) in enumerate(zip(owners, coords, strict=True)):
        left, top, right, bottom = boxes[a + word]
        assert (
            top == clip[1] and bottom == clip[3] and left <= clip[0] < clip[2] <= right
        )
        if word != prev:
            assert clip[0] == left
            if word > 0:
                assert reading.cells[i + word - 1] == api.plane.atlas()[0].anonymous()
        if i + 1 == len(owners) or owners[i + 1] != word:
            assert clip[2] == right
        if i + word in uncertain:
            assert (
                owners.count(word) == 1
                and reading.cells[i + word] == original.cells[word]
            )
        prev = word
    restored = api.plane.terminal(api.plane.project(reading.cells, unknown=uncertain))
    assert (
        restored == answer["spelling"]
        and restored.replace(api.plane.UNKNOWN, "").strip() == answer["text"]
    )


def verify_page(archive, r, raw, record):
    assert all(record[k] == r[k] for k in ("index", "document", "page"))
    assert digest(raw) == r["encoded"] == record["source"]
    im = api.source_image(raw)
    assert [im.height, im.width] == record["size"]
    assert record["pixels"] == api.px.fingerprint(api.px.picture(api.paper(im)))
    proposal = api.Regions(
        np.asarray(record["boxes"], np.int32).reshape(-1, 4),
        np.asarray(record["lines"], np.int32),
        np.asarray(record["scores"], np.float32),
    )
    if record["error"] is not None:
        assert not len(proposal)
    layout = None
    for q, a in zip(r["queries"], record["queries"], strict=True):
        assert q["id"] == a["id"] and digest(q["question"].encode()) == a["question"]
        assert archive.get(a["print"]) == c.t.typeset(q["question"])
        assert list(a["results"]) == list(VIEWS)
        for result in a["results"].values():
            assert set(result) == set(ARMS)
            if layout is None:
                layout = result["geometry"]
            if result["geometry"] != layout:
                raise ValueError("Question entered geometry control")
            for arm in ARMS:
                check_answer(archive, im, record["boxes"], result[arm])


def count(rows):
    qs = [x for r in rows for x in r["queries"]]
    totals = Counter()
    for question in qs:
        for outcomes in question["results"].values():
            for result in outcomes.values():
                totals[result["status"]] += 1
                if result["original"] is not None:
                    totals["words"] += result["original"]["cells"]
                    totals["unencoded"] += result["original"]["unencoded"]
                    totals["characters"] += result["divided"]["cells"]
                    totals["unread"] += len(result["uncertain"])
    return dict(
        pages=len(rows),
        documents=len({r["document"] for r in rows}),
        questions=len(qs),
        boxes=sum(len(r["boxes"]) for r in rows),
        failures=sum(r["error"] is not None for r in rows),
        conditions=len(qs) * len(VIEWS) * len(ARMS),
        totals=dict(totals),
    )


def capture(split, pin):
    start = perf_counter()
    p.bounds(20, True)
    bound = bind(pin)
    out, records, file = paths(split)
    if any(k.exists() for k in (out, records, file)):
        raise FileExistsError(split)
    joint = lexicon()[1]
    rows = []
    with c.job(0.77) as run:
        assert run.world == 1
        before = c.energy(run.gpus)
        t0 = perf_counter()
        reader = engine.load(pin, device=run.device, arms=ARMS)
        load = perf_counter() - t0
        with Archive(file, True, joint) as archive:
            for r, raw in samples(split):
                rows.append(collect(r, raw, reader, archive))
                if len(rows) % 25 == 0:
                    usage = c.resources(start)
                    print(
                        "images",
                        split,
                        len(rows),
                        round(usage["wall_seconds"], 2),
                        usage["allocated"],
                        flush=True,
                    )
                    c.ensure(usage)
        torch.cuda.synchronize()
        after = c.energy(run.gpus)
        summary = count(rows)
        assert (summary["pages"], summary["questions"]) == (
            (519, 2097) if split == "diagnostic" else (256, 256)
        )
        sig = p.save_rows(records, rows)
        assert list(p.load_rows(records, sig)) == rows
        digest = p.sha(file)
        cost = c.resources(start)
        c.ensure(cost)
    p.write(
        out,
        dict(
            binding=bound,
            summary=summary,
            split=split,
            records=sig,
            packets=digest,
            cost=cost,
            before=before,
            after=after,
            restore_seconds=load,
        ),
    )
    print("terminal", p.sha(out), summary, cost, flush=True)


def verified(split, pin, b):
    source, records, file = paths(split)
    if not pin or p.sha(source) != pin:
        raise ValueError("Missing external capture signature")
    row = p.read(source)
    if row["binding"] != b or row["split"] != split or p.sha(file) != row["packets"]:
        raise ValueError("Capture changed")
    rows = list(p.load_rows(records, row["records"]))
    if count(rows) != row["summary"]:
        raise ValueError("Incomplete observations")
    return rows


def freeze(model, diagnostic, validation):
    started = perf_counter()
    root = p.bounds(6, False)
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    b = bind(model)
    result = {}
    joint = lexicon()[1]
    for split, pin in zip(DATASETS, (diagnostic, validation), strict=True):
        rows = verified(split, pin, b)
        with Archive(paths(split)[2], False, joint) as archive:
            for i, ((r, raw), rec) in enumerate(zip(samples(split), rows, strict=True)):
                verify_page(archive, r, raw, rec)
                if i % 50 == 49:
                    print(split, i + 1, round(perf_counter() - started, 2), flush=True)
        result[split] = count(rows)
    cost = p.receipt(root, started)
    if cost["seconds"] > 1500 or cost["swap_bytes"]:
        raise RuntimeError("Authentication cost")
    p.write(
        FREEZE,
        dict(binding=b, pins=[diagnostic, validation], summary=result, cost=cost),
    )
    print("terminal", p.sha(FREEZE), result, cost, flush=True)


def closed(pin):
    if not pin or p.sha(FREEZE) != pin:
        raise ValueError("Supply joint freeze before any comparison")
    row = p.read(FREEZE)
    b = bind(row["binding"]["models"])
    if row["binding"] != b:
        raise ValueError("Release changed")
    records = {s: verified(s, x, b) for s, x in zip(DATASETS, row["pins"], strict=True)}
    if {s: count(y) for s, y in records.items()} != row["summary"]:
        raise ValueError("Missing verification")
    return records


def main(stage, *args):
    os.umask(0o077)
    if stage == "freeze":
        freeze(*args)
    else:
        capture(stage, *args)


if __name__ == "__main__":
    main(*sys.argv[1:])
