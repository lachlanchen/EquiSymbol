"""Two schedules for the same weights, with a strict byte check within each."""

from collections import Counter
from itertools import zip_longest
from types import SimpleNamespace
from zipfile import ZipFile

import torch

from equisymbol.answer_runs import decoder
from equisymbol.paired_stream import PairedStrip, parts
from equisymbol.marked_paragraphs import measure, sight
from equisymbol.studio_ink import assets
from equisymbol.written_numbers import forms
from research.marked_paragraphs import capture, observe, study as marks
from research.reading_spaces import replies, study as gap
from research.visual_dialogue import common as c
from research.written_numbers import emit, observe as eyes, study as calc


def digest(blob):
    return c.digest(blob) if blob else None


def reopen(raw, prior, log, *, source=False):
    # Never replace the packet. Compare its actual bytes with the original receipt.
    assert c.digest(raw) == prior
    stream = PairedStrip.loads(raw)
    newer = stream.eqr
    again = PairedStrip.loads(newer)
    assert again == stream and len(stream) == len(again)
    log["packets"] += 1
    if newer != raw:
        # Only the compression of the photographed plane is allowed to differ.
        from radial.stream_exchange import HEADER

        a, b = parts(raw)
        alternate, t = parts(newer)
        size = HEADER.size + HEADER.unpack_from(a)[-2]
        assert source and b == t and a[:size] == alternate[:size]
        assert all(
            (u.width, u.height, u.rgba) == (v.width, v.height, v.rgba)
            for u, v in zip(stream.original.cells, again.original.cells, strict=True)
        )
        log["original_recompressed"] += 1
    return stream


def output(doc):
    return c.digest(doc.eqr) if doc else None


def check_ink(result, log):
    for label in ("source", "question", "reply", "citation"):
        field = getattr(result, label, None)
        if field:
            seen = reopen(
                field.eqr, field.record["eqr_sha256"], log, source=label == "source"
            )
            assert len(seen) == field.record["count"]


def equal(doc, signature):
    return output(doc) == signature


def note(left, right, stats):
    stats["calls"] += 1
    if left == right:
        stats["identical_path"] += 1
    else:
        where = next(
            i
            for i, (a, b) in enumerate(zip_longest(left, right, fillvalue=object()))
            if a != b
        )
        stats["changed_path"] += 1
        stats[f"first_difference_at_{where}"] += 1


def quote(record):
    def key(v):
        return digest(v) if isinstance(v, bytes) else v

    return (
        key(record["packet"]),
        key(record["quote"]),
        record["stop"],
        record["status"],
        tuple(record["interval"] or ()),
        tuple(d["action"] for d in record["decisions"]),
    )


def quotation(out):
    data = out.report
    status = data["writing"]
    return (
        output(out.reply),
        output(out.citation),
        status["stop"],
        data["status"],
        tuple(data["bounds"] or ()),
        tuple(d["action"] for d in status["steps"]),
    )


def calculation(record):
    return (
        record.get("output") or digest(record.get("packet")),
        record["stop"],
        tuple(record["actions"]),
        tuple(record["widths"]),
        record["text"],
    )


def written(out):
    data = out.report["writing"]
    return (
        output(out.reply),
        data["stop"],
        tuple(data["actions"]),
        tuple(data["widths"]),
        out.reply.text if out.reply else "",
    )


def match(tags, live, archive, packed, single, stats, path):
    if archive != packed or live != single:
        raise ValueError(
            f"Within-shape drift on {tags}, batch={archive!=packed}, one={live!=single}"
        )
    stats["archive"] += 1
    stats["single"] += 1
    stats["same_across_shapes"] += int(archive == live)
    note(archive[path], live[path], stats)


@torch.no_grad()
def spaced(app, photos, records, live):
    pen = app.app.base.letters.pen
    app.app.base.tasks.select("reader")
    rows = [
        (
            r,
            SimpleNamespace(line=range(r["positions"]), within=True)
            if not r["missing"]
            else None,
            None,
        )
        for r in records
    ]
    stats = Counter()
    with ZipFile(gap.file(photos, replies.pre.PACKETS)) as book:
        for group in replies.emit.groups(rows):
            if not any(i in live for i in group):
                continue

            def read(k):
                raw = book.read(k + ".eqr")
                assert digest(raw) == k
                return raw

            frames = [
                decoder.Frames.see(
                    pen.tape, read(records[i]["p"]), read(records[i]["q"])
                )
                for i in group
            ]
            assert all(
                len(f.example.line) == records[i]["positions"]
                for f, i in zip(frames, group, strict=True)
            )
            full = pen.batch(frames, "page")
            for i, f, x in zip(group, frames, full, strict=True):
                if i in live:
                    single = pen.batch([f], "page")[0]
                    match(
                        ("spaces", i),
                        live[i],
                        quote(records[i]["reply"]),
                        quote(x),
                        quote(single),
                        stats,
                        -1,
                    )
            stats["groups"] += 1
    assert stats["calls"] == len(live) == 12
    return stats


@torch.no_grad()
def arithmetic(app, cameras, records, live):
    tap = app.app.base.standard
    pen = forms.Writer(tap.tape, tap.net)
    jobs = {
        i: max(v["lengths"].values())
        for i, v in enumerate(records)
        if v["status"] == "ready"
    }
    stats = {}
    with ZipFile(calc.file(cameras, eyes.SHOTS)) as images:
        for mode, results in live.items():
            stats[mode] = q = Counter()
            assets.switch(app.app.base.tasks, mode)
            model = forms.Form(tap.tape, mode)
            for group in emit.batches(jobs):
                if not any(i in results for i in group):
                    continue
                inputs = []
                for i in group:
                    row = records[i]
                    raw = images.read(row["packet"] + ".eqr")
                    assert digest(raw) == row["packet"]
                    entry = model.open(raw)
                    assert len(entry.line) == row["lengths"][mode]
                    inputs.append(entry)
                all_ = pen.write(inputs)
                for i, j, item in zip(group, inputs, all_, strict=True):
                    if i in results:
                        one = pen.write([j])[0]
                        match(
                            (mode, i),
                            results[i],
                            calculation(records[i]["answers"][mode]),
                            calculation(item),
                            calculation(one),
                            q,
                            2,
                        )
                q["groups"] += 1
            assert q["calls"] == len(results) == 12
    return stats


@torch.no_grad()
def drawings(app, doc, answers, live):
    rows = list(marks.rows(doc, capture.DOC))
    pen, scorer = app.restore()
    stats = Counter()

    def key(i, j):
        return rows[i]["n"], rows[i]["role"], j

    with ZipFile(marks.file(doc, capture.BOOK)) as gallery:
        for group in observe.batches(rows):
            if not any(key(i, j) in live for i, j in group):
                continue
            samples = [capture.decode(rows[i]["queries"][j]) for i, j in group]
            both = sight.observe(pen.net, samples)
            for (i, j), y, feature in zip(group, samples, both, strict=True):
                tag = key(i, j)
                if tag not in live:
                    continue
                r = rows[i]
                src = capture.get(gallery, r["source"])
                question = capture.get(gallery, r["asked"][j])
                loc = r["positions"]
                assert y == sight.Request.from_packet(pen.book, src, question, loc)
                y.verify(pen.book, src, question, loc)
                ref = answers[tag[:2]]["arms"]["pair"][j]
                assert (
                    r["source"] == ref["source"]
                    and r["asked"][j] == ref["question"]
                    and ref["stop"] == "one"
                )
                record = (
                    (ref["index"],),
                    ref["position"],
                    ref["reply"],
                    "single_selection",
                )

                def result(a):
                    chosen = measure.choice(scorer.scores(a))["index"]
                    return (
                        (chosen,),
                        loc[chosen],
                        digest(measure.return_glyph(src, loc, chosen)),
                        "single_selection",
                    )

                solo = sight.observe(pen.net, [y])[0]
                match(tag, live[tag], record, result(feature), result(solo), stats, 0)
            stats["groups"] += 1
    assert stats["calls"] == len(live) == 16
    return stats


def accepted(items):
    fields = (
        items["spaces"]["shape"],
        items["numbers"]["shape"]["work"],
        items["numbers"]["shape"]["number"],
        items["figures"]["shape"],
    )
    return all(
        a["calls"] == a["archive"] == a["single"] == n
        for a, n in zip(fields, (12, 12, 12, 16), strict=True)
    )
