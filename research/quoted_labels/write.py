"""Hold fixed the real prior reading and interventions, never consume gold targets."""

from contextlib import ExitStack
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from equisymbol.visual_dialogue import (
    entry_vision as ev,
    caption_view as layer,
    library,
    ink_writer,
)
from research.visual_dialogue import common as c, responses, device, prepare
from research.reading_field import study as d
from research.open_library import mask, study as prior
from . import study as s


def old(pin):
    checked = prior.read("recount", pin)
    assert checked["requests"] == 128
    result = prior.read("result", checked["result"])
    closure = prior.read("mask", result["mask"])
    run = prior.read("write", closure["write"])
    assert closure["logical"] == 32
    return run


def inputs(run):
    sources = mask.old.read_sources(mask.prior.read("data", run["data"]))
    replies = c.consume(prior.W / "answers.jsonl.gz", run["outputs"])
    assert len(sources) == 64
    seen = set()
    photos = set()
    with ExitStack() as stack:
        books = mask.old.banks(stack)
        archive = stack.enter_context(
            ZipFile(c.check(prior.W / "packets.zip", run["archive"]))
        )
        for row, answer in zip(sources, replies, strict=True):
            assert row["rank"] == answer["rank"]
            book = books[row["pool"]]
            for index, (query, cell) in enumerate(
                zip(row["questions"], answer["turns"], strict=True)
            ):
                assert cell["photo"] == query["photo"]
                reply = mask.restore(archive, book, row["pool"], cell, seen, photos)
                yield row, index, cell, reply, book
        assert len(archive.namelist()) == len(seen) + len(photos)
        assert set(archive.namelist()) == {h + ".eqg" for h in seen} | {
            h + ".png" for h in photos
        }


def pair(reply):
    table = reply.sheet.table
    first, ids = ev.reread(table, reply.selected)
    view = layer.render(table, first.ink)
    view.verify(first.ink)
    meta = dict(observed=view.metadata(), original=c.digest(first.payload), marks=ids)
    return first, view, mask.canonical(meta)


def picture(archive, seen, raw):
    h = c.digest(raw)
    if h not in seen:
        entry = ZipInfo(h + ".eqg")
        entry.compress_type = ZIP_DEFLATED
        archive.writestr(entry, raw)
        seen.add(h)
    return h


def issue(net, proc, row, index, prior_reply, archive, seen):
    out = dict(
        rank=row["rank"],
        question=index,
        photo=row["questions"][index]["photo"],
        history=None,
        replies={},
    )
    if prior_reply.sheet is None:
        return out
    first, preview, out["history"] = pair(prior_reply)
    page = library.photograph(proc, prior_reply.sheet.table)
    question = mask.old.visual(row["questions"][index], proc)
    for method, im in zip(s.MODES, (preview.blank, preview.paper), strict=True):
        begin = device.tick()
        x = layer.request(proc, page, question, im)
        (answer,) = ink_writer.write(net, [x], delta=None, limit=192)
        elapsed = device.tick() - begin
        packet = ev.visible.concatenate(first, answer.displayed)
        ref = responses.archive(archive, seen, answer)
        out["replies"][method] = dict(
            words=ref,
            packet=picture(archive, seen, packet.payload),
            positions=len(x.ids),
            grid=[list(w.grid) for w in x.planes],
            ids=c.digest(c.orjson.dumps(x.ids)),
            seconds=elapsed,
        )
    a, b = out["replies"].values()
    for k in ("positions", "ids", "grid"):
        assert a[k] == b[k]
    if not len(first.ink):
        assert a["packet"] == b["packet"] and a["words"] == b["words"]
    return out


def main(pin):
    start = s.begin("write", True)
    run = old(pin)
    bind = run["bindings"] | s.bind(
        prior.path("write"),
        prior.path("recount"),
        prior.path("result"),
        prior.path("mask"),
    )
    if s.CACHE.exists() or s.RUN.exists():
        raise FileExistsError(s.CACHE)
    saved = []
    gpu = {}
    seen = set()
    with TemporaryDirectory(dir=s.W) as tmp:
        dest = Path(tmp) / "packets.zip"
        with d.restore("8b", gpu) as (net, proc), ZipFile(dest, "x") as z:
            prepare.address(proc)
            for row, i, _, reply, _ in inputs(run):
                saved.append(issue(net, proc, row, i, reply, z, seen))
                if len(saved) % 8 == 0:
                    print("requests", len(saved), flush=True)
        assert len(saved) == 128
        counts = [x for x in saved if x["history"]]
        assert len(counts) == run["counts"]["opened"]
        c.verify(bind)
        dest.rename(s.CACHE)
    s.publish(
        "write",
        start,
        bind,
        previous=pin,
        archive=c.sha(s.CACHE),
        outputs=c.rows(s.RUN, saved),
        gpu=gpu,
        requests=len(saved),
        issued=2 * len(counts),
        packets=len(seen),
        positions=sum(x["replies"]["blank"]["positions"] for x in counts),
        with_marks=sum(bool(x["history"]["marks"]) for x in counts),
        elapsed={k: sum(x["replies"][k]["seconds"] for x in counts) for k in s.MODES},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
