"""Audit first eligible English and Chinese requests after the CPU reference closes.

Nothing in a transport branch is allowed to change the cells. A new drawing
*can* change the model's decision and has no spelling by construction.
"""

from __future__ import annotations

from base64 import b64decode
from collections import Counter, defaultdict
from hashlib import sha256
import os
from statistics import median
import sys
from time import perf_counter

from PIL import Image
from radial import stream_glance_desk as app
from radial.stream_exchange import dumps, loads
from radial.stream_folio import Folio, png
from radial.stream_token_marks import vocabulary, partner_bytes
from research import verify_stream_glance as replay
from research.check_excerpt_browser import PUBLIC, PRIVATE, PLAN, FILES
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

LOG = PRIVATE / "transport.jsonl.gz"
REPORT = PUBLIC / "transport.json"
VARIANTS = ("text", "bytes", "native", "partner", "frames", "sheet", "eqg")
extra = replay.run.extra


def colour():
    mark = Image.new("RGBA", (31, 23), (255, 110, 17, 0))
    for a in range(19):
        mark.putpixel((a + 5, 2 + a), (90, 32, 184, 255))
        mark.putpixel((24 - a, a + 2), (5, 154, 78, 155))
    return mark


def formats(kind, text, page, joint):
    """Return HTTP fields plus independently retained byte strings."""
    if kind == "text":
        return [dict(text=text)], None
    if kind == "bytes":
        blobs = [bytes((x,)) for x in text.encode()]
        return [dict(bytes=[app.io.data(b) for b in blobs])], blobs
    if kind in ("native", "partner"):
        symbols = vocabulary() if kind == "native" else partner_bytes()
        ids = list(symbols.encode(text))
        table = symbols.vocabulary if kind == "native" else symbols.words
        return [{kind: ids}], [table[i] for i in ids]
    if kind == "frames":
        frames = [dict(frame=app.io.data(f)) for f in page.pages()]
        assert 0 < len(frames) <= 33
        return frames, None
    if kind == "sheet":
        return [dict(stream=app.io.data(app.sheet(page)))], None
    if kind == "eqg":
        return [dict(stream=app.io.data(dumps(joint.encode(page))))], None
    raise ValueError(kind)


def contact(kind, fields, source, page, doc, blobs):
    assert doc.visual == page and len(doc.readings) == len(page)
    if kind in ("frames", "sheet", "eqg"):
        assert all(x is None for x in doc.readings)
        return
    assert "".join(doc.readings) == source
    if blobs is None:
        assert kind == "text"
        return
    assert len(fields) == 1 and b"".join(blobs) == source.encode()
    j = lo = 0
    for value, spans in zip(doc.readings, doc.index[0]["pieces"], strict=True):
        body = bytearray()
        for i, a, b in spans:
            assert i == j and a == lo and lo < b <= len(blobs[i])
            body.extend(blobs[i][a:b])
            lo = b
            if lo == len(blobs[i]):
                j += 1
                lo = 0
        assert body == value.encode()
    assert j == len(blobs) and lo == 0


def output(record, joint, answer, source):
    pointer, errors = app.Edges.receive(b64decode(record["address"]))
    assert not any(errors) and pointer.subset(source) == answer.pictures
    assert pointer.left == record["start"] == answer.start and record["stop"] == answer.stop
    assert b64decode(record["address"]) == answer.coordinate
    assert record["ink"] == record["packet"]["surface"] == answer.pictures.fingerprint
    assert record["probability"] == answer.probability and record["second"] == answer.alternative
    assert (
        app.unpack(b64decode(record["sheet"]))
        == Folio.join([b64decode(b) for b in record["frames"]])
        == answer.pictures
    )
    readback = joint.read(loads(b64decode(record["packet"]["eqg"]), joint))
    assert readback.cells.strip_labels() == answer.pictures and not any(
        a or b for a, b in readback.errors
    )


def check(desk, pair, labels, kinds=VARIANTS):
    q, p = pair
    net = desk.reader
    start = perf_counter()
    answer = net.select(q, p)
    t1 = perf_counter()
    mem = net.page(p)
    t2 = perf_counter()
    cached = net.select(q, p, memory=mem)
    t3 = perf_counter()
    assert cached == answer
    rows = {}
    calls = 0

    def ask(tag, fields, edit=None):
        nonlocal calls
        body = dict(op="excerpt", question=fields[0], page=fields[1], projection=True)
        if edit:
            body.update(edit=edit)
        result = desk.request(body)
        assert result["initial"] == p.fingerprint and result["question"]["ink"] == q.fingerprint
        rows[tag] = dict(result["seconds"])
        calls += 1
        return result

    for kind in kinds:
        tick = perf_counter()
        bundles = [
            formats(kind, label, page, desk.joint) for label, page in zip(labels, pair, strict=True)
        ]
        dt = perf_counter() - tick
        fields = [a for a, b in bundles]
        documents = []
        for (data, tokens), title, page in zip(bundles, labels, pair, strict=True):
            doc = app.message(desk.camera, data)
            contact(kind, data, title, page, doc, tokens)
            documents.append(doc)
        result = ask(kind, fields)
        rows[kind].update(encoding=dt)
        assert result["page"]["ink"] == p.fingerprint
        output(result["result"], desk.joint, answer, p)
        projection = result["projection"]
        if kind == "text":
            inputs = fields
            target = result["result"]
            text = "".join(documents[-1].readings[answer.start : answer.stop])
        assert result["result"] == target
        if kind in ("frames", "sheet", "eqg"):
            assert projection["text"] is None and projection["native_ids"] is None
        else:
            assert projection["text"] == text == vocabulary().decode(projection["native_ids"])
    at = answer.start

    def replace(raw):
        return dict(bind=p.fingerprint, at=at, mark=app.io.data(raw))

    patch = colour()
    edit = replace(png(patch))
    changed = app.repaint(app.message(desk.camera, inputs[1]), edit)
    assert changed.visual.cells[at].original().tobytes() == patch.tobytes()
    assert (
        changed.visual != p
        and changed.visual.cells[:at] == p.cells[:at]
        and changed.visual.cells[at + 1 :] == p.cells[at + 1 :]
    )
    assert changed.readings[at] is None
    new = net.select(q, changed.visual)
    edited = ask("changed", inputs, edit)
    assert edited["page"]["ink"] == changed.visual.fingerprint
    output(edited["result"], desk.joint, new, changed.visual)
    included = new.start <= at < new.stop
    assert (edited["projection"]["text"] is None) == included
    if included:
        assert new.pictures.cells[at - new.start].rgba == patch.tobytes()
        assert edited["projection"]["native_ids"] is None
    else:
        assert edited["projection"]["text"] == "".join(changed.readings[new.start : new.stop])
    again = ask("restored", inputs, replace(png(p.cells[at].original())))
    assert again["page"]["ink"] == p.fingerprint and again["result"] == target
    output(again["result"], desk.joint, answer, p)
    # Restoring identical pixels by file does not restore a text sidecar.
    assert again["projection"]["text"] is None
    return dict(
        timing=rows,
        calls=calls,
        full=t1 - start,
        page=t2 - t1,
        cached=t3 - t2,
        interval=[answer.start, answer.stop],
        cells=list(map(len, pair)),
        fingerprint=answer.pictures.fingerprint,
        address=sha256(answer.coordinate).hexdigest(),
        changed=[new.start, new.stop],
        included=included,
        stable=answer.coordinate == new.coordinate,
        edited=new.pictures.fingerprint,
    )


def report(rows, kinds):
    items = defaultdict(list)
    for r in rows:
        for key in ("full", "page", "cached"):
            items[key].append(r[key])
        for k, v in r["timing"].items():
            for field, cost in v.items():
                items[k + "." + field].append(cost)
    return dict(
        n=len(rows),
        cells=sum(sum(r["cells"]) for r in rows),
        per_condition={k: len(items[k + ".read"]) for k in kinds},
        requests=sum(r["calls"] for r in rows),
        cpu_exact=sum(r["exact"] for r in rows),
        cached_equal=len(rows),
        unchanged_address=sum(r["stable"] for r in rows),
        included=sum(r["included"] for r in rows),
        excluded=sum(not r["included"] for r in rows),
        restored=len(rows),
        seconds={k: dict(total=sum(v), median=median(v)) for k, v in sorted(items.items())},
    )


def bindings(control):
    if not __debug__ or not app.FIT or sha(replay.REPLAY) != control or sha(PUBLIC / "plan.md") != PLAN:
        raise ValueError("Require desk protocol, primary CPU replay and fit")
    evidence = read(replay.REPLAY)
    bind = evidence["bindings"]
    assert replay.bindings(bind["score"], bind["replies"]) == bind
    assert sha(replay.LOG) == evidence["ledger"]
    assert app.FIT == read(replay.run.FREEZE)["bindings"]["terminals"]["fits"]["shift"]
    assert sha(extra.REPORT) == replay.run.FRESH
    paths = (
        *FILES,
        "research/verify_stream_excerpt.py",
        "radial/glyph_input.py",
        "radial/stream_token_marks.py",
        "radial/stream_ink_sheet.py",
        "radial/stream_auto_input.py",
        "radial/stream_canvas_desk.py",
        "radial/stream_exchange.py",
        "radial/stream_codec.py",
    )
    return dict(
        assessment=control,
        plan=PLAN,
        fit=app.FIT,
        source=replay.run.FRESH,
        ledger=evidence["ledger"],
        files={f: sha(f) for f in paths},
    )


def main(control):
    start = perf_counter()
    cg = cpu()
    if REPORT.exists() or LOG.exists() or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Check prior run and affinity")
    bound = bindings(control)
    index = {r["index"]: r for r in load_rows(replay.LOG, bound["ledger"]) if r["section"] == "new"}
    _, entries = extra.prior.census.screened(extra.SCREENED)
    pages = {v["rank"]: v for v in entries}
    assert len(pages) == len(entries)
    joint = replay.run.lexicon()[1]
    desk = app.Excerpt(joint)
    _ = desk.reader
    assert desk.camera.symbols is not None
    codec = vocabulary()
    shared = partner_bytes()
    kinds = VARIANTS
    totals = Counter()
    excluded = Counter()
    ledger = []
    assert len(extra.LANG) == 2
    for index_number, (s, q, p) in enumerate(extra.read_source(replay.run.FRESH)):
        lang = s["language"]
        if totals[lang] >= 32:
            continue
        assert lang in extra.LANG
        entry = pages[s["rank"]]
        assert entry["group"] == s["group"] and entry["language"] == lang
        assert sha256(entry["id"].encode()).hexdigest() == s["addresses"]
        labels = entry["question"], entry["context"]
        if any(len(t) > 4096 or not t for t in labels):
            excluded[lang + "/length"] += 1
            continue
        if any(codec.decode(codec.encode(t)) != t for t in labels):
            excluded[lang + "/native"] += 1
            continue
        if any(sum(cell.width * cell.height for cell in page.cells) > 4000000 for page in (q, p)):
            excluded[lang + "/area"] += 1
            continue
        row = check(desk, (q, p), labels, kinds)
        earlier = index[index_number]
        assert (
            earlier["selected"] == row["interval"]
            and earlier["picture"] == row["fingerprint"]
            and earlier["coordinate"] == row["address"]
            and earlier["cells"] == sum(row["cells"])
        )
        totals[lang] += 1
        ledger.append(
            dict(lang=lang, at=index_number, original=s["index"], exact=earlier["cpu_exact"], **row)
        )
        if len(ledger) % 8 == 0:
            print("checked", len(ledger), flush=True)
    assert len(index) == 903
    reports = {lang: report([r for r in ledger if r["lang"] == lang], kinds) for lang in extra.LANG}
    assert reports and bound == bindings(control)
    assert all(r["calls"] == len(kinds) + 2 for r in ledger)
    assert all(not r["stable"] or r["included"] for r in ledger)
    marks = sha256(png(colour())).hexdigest()
    PRIVATE.mkdir(exist_ok=True, parents=True)
    save_rows(LOG, ledger)
    resources = receipt(cg, start)
    assert resources["seconds"] <= 5400 and resources["swap_bytes"] == 0
    write(
        REPORT,
        dict(
            bindings=bound,
            substitution=marks,
            kinds=kinds,
            reports=reports,
            excluded=dict(excluded),
            all_inputs=report(ledger, kinds),
            ledger=sha(LOG),
            native=codec.sha,
            partner=sha256(b"".join(len(x).to_bytes(4, "little") + x for x in shared.words)).hexdigest(),
            cost=resources,
        ),
    )
    print(sha(REPORT), totals, excluded, resources)


if __name__ == "__main__":
    main(*sys.argv[1:])
