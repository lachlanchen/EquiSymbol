"""Single-image title requests, singleton mixed answers, and changed row order.

Only the source projection is loaded. The recorded typed-font control on the
first eight entries uses the supplied sheet. All outputs are private until
the join and review. Retain the actual physical frames, including mistakes.
"""

from collections import Counter
from contextlib import ExitStack
from types import SimpleNamespace
from zipfile import ZipFile
import sys
from equisymbol import sightline_model
from equisymbol.visual_dialogue import (
    atlas_book,
    volume,
    library,
    columns,
    ink,
    prompt,
    glyph_citations as gc,
)
from research.inline_glyphs import traces
from research.visual_library import ledger
from research.visual_dialogue import common as c, device, responses, prepare
from research.reading_field import study as d
from . import study as s


def banks(stack):
    return {
        k: stack.enter_context(atlas_book.open_book(path))
        for k, path in (("sign", "commons"), ("word", "fit"))
    }


def read_sources(data):
    rows = list(c.consume(s.W / "sources.jsonl.gz", data["sources"]))
    assert len(rows) * 2 == data["requests"]
    assert len({r["rank"] for r in rows}) == len(rows)
    for pool in ("sign", "word"):
        assert [q["index"] for q in rows if q["pool"] == pool] == list(
            range(data["pools"][pool]["n"])
        )
    return rows


def visual(q, proc):
    image = ink.snapshot(q["text"])
    if ink.visual_hash(image) != q["photo"]:
        raise ValueError("Question photograph changed")
    return prompt.Plane.prepare(proc, image, prompt.ASK)


def supplied(row, book):
    raw = book.lookup(row["title"])
    assert raw.group == row["group"]
    table = volume.table(book, raw)[0]
    changed = table.rotated()
    assert row["supplied"] == ledger.summary(table) and row["moved"] == ledger.summary(
        changed
    )
    return table, changed


def run(row, book, proc, net, adapters, archive, seen, counts, timing):
    before = device.tick()
    given, moved = supplied(row, book)
    qs = []
    for q in row["questions"]:
        prompt_plane = visual(q, proc)
        start = device.tick()
        timing["preparation_s"] += start - before
        title = gc.title(net, proc, prompt_plane)
        actual, status = library.read_page(book, title)
        shared = actual is not None and ledger.summary(actual) == row["supplied"]
        archived = dict(
            limit=columns.MAX_TITLE, **responses.archive(archive, seen, title)
        )
        counts["requests"] += 1
        counts["opened"] += actual is not None
        counts["shared"] += shared
        timing["title_s"] += device.tick() - start

        def emit(mode, name, table, pictured=True):
            t = device.tick()
            observed = []
            ans = gc.write(
                net,
                proc,
                prompt_plane,
                table,
                delta=adapters[mode],
                pictured=pictured,
                before_feedback=lambda j, event: observed.append(event),
            )
            assert tuple(observed) == ans.mixed.path
            elapsed = device.tick() - t
            timing[mode + "_" + name + "_s"] += elapsed
            counts["physical"] += 1
            counts["steps"] += len(observed)
            counts["originals"] += len(ans.citations)
            counts["caps"] += ans.mixed.stop == "cap"
            return dict(
                mode=ans.mode,
                seconds=elapsed,
                input=ledger.summary(table),
                answer=traces.archive(archive, seen, ans.mixed),
                inputs=ans.inputs,
                sites=ans.citations,
            )

        methods = {}
        for mode in s.MODES:
            first = emit(mode, "actual", actual) if actual is not None else None
            second = first if shared else emit(mode, "supplied", given)
            moved_answer = emit(mode, "moved", moved)
            baseline = emit(mode, "digits", given, False) if row["index"] < 8 else None
            methods[mode] = dict(
                actual=first, supplied=second, moved=moved_answer, digits=baseline
            )
        qs.append(
            dict(
                photo=q["photo"],
                title=archived,
                status=status,
                shared=shared,
                methods=methods,
            )
        )
        before = device.tick()
    print(
        row["pool"],
        row["index"],
        counts["steps"],
        counts["originals"],
        round(sum(timing.values()), 2),
        flush=True,
    )
    return dict(rank=row["rank"], turns=qs)


def main(pin):
    start = s.begin("write", True)
    data = s.read("data", pin)
    source = read_sources(data)
    bound = data["bindings"] | s.bind(
        s.path("data"),
        s.R / "write.py",
        c.R / "responses.py",
        c.R / "device.py",
        "research/inline_glyphs/traces.py",
        sightline_model.ROOT / "ink-prediction/ink.safetensors",
    )
    seen = set()
    gpu = {}
    timing = Counter()
    counts = Counter()
    path = s.W / "packets.zip"
    with ExitStack() as stack:
        books = banks(stack)
        net, proc = stack.enter_context(d.restore("8b", gpu))
        prepare.address(proc)
        gc.alphabet().check(proc)
        base = SimpleNamespace(net=net)
        adapters = {m: sightline_model.restore(base, m)[0] for m in s.MODES}
        assert adapters["original"] is None
        trainable = sum(t.numel() for t in adapters["ink"].parameters())
        with ZipFile(path, "x") as archive:
            outputs = [
                run(
                    r,
                    books[r["pool"]],
                    proc,
                    net,
                    adapters,
                    archive,
                    seen,
                    counts,
                    timing,
                )
                for r in source
            ]
    assert counts["requests"] == data["requests"] and trainable == 12124160
    s.publish(
        "write",
        start,
        bound,
        data=pin,
        seconds=timing,
        trainable=trainable,
        gpu=gpu,
        counts=counts,
        packet_count=len(seen),
        archive=c.sha(path),
        outputs=c.rows(s.W / "answers.jsonl.gz", outputs),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
