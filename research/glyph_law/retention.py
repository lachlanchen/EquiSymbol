"""Authenticate every mark, then score the four previously registered suites."""

from collections import Counter
from contextlib import closing, nullcontext
from time import perf_counter
import sys

from research import score_stream_written_answers as exam
from research import score_stream_written_illustrations as image
from research import score_stream_written_transfer as novel
from research import read_stream_written_answers as reader
from research.stream_exam_kit import save_rows, load_rows
from research.glyph_law import inputs as src, emit
from research.glyph_law.emit import old
from research.stream_legend import read, write, sha


TASK = "retention"
CODE = (
    "research/glyph_law/retention.py",
    "research/score_stream_written_illustrations.py",
    "research/score_stream_written_transfer.py",
    "research/score_stream_written_answers.py",
    "research/grade_stream_dialogue.py",
    "research/enroll_stream_written_transfer.py",
)
PUBLIC = src.PUBLIC / TASK
HERE = src.LOCAL / "readback"


def path(arm, tag):
    return HERE / arm / (tag + ".jsonl.gz")


def visit(q, item, source, frozen, shelf):
    if item["uid"] != q.uid:
        raise ValueError("Unaligned source")
    first = reader.recover(q, item["call"])
    primary = first
    follow = None
    request = None
    meta = None
    if first is not None:
        assert old.record.write(q.page, first) == item["call"]
    if shelf is not None and first is not None:
        meta, follow = source.retrieve(q, first, frozen, shelf)
        if follow is not None:
            primary = reader.recover(follow, item["continuation"])
            request = reader.inspect(first, frozen, source.joint.known)
            assert old.record.write(follow.page, primary) == item["continuation"]
    if meta != item["visit"] or (follow is None) != (item["continuation"] is None):
        raise ValueError("Unverified request, visit or book")
    answer = reader.inspect(primary, frozen, source.joint.known)
    return dict(uid=q.uid, visit=meta, request=request, answer=answer)


def read_sheets(arm, suite, signal, registry, source, frozen, events):
    srcs = old.sweep.verify(suite, source.cases(suite, old.sweep.TRANSFER), registry)
    raw = load_rows(emit.raw(TASK, arm, suite), signal)
    with closing(old.plan.app.library()) if suite == "search" else nullcontext() as shelf:
        for q, item in zip(srcs, raw, strict=True):
            row = visit(q, item, source, frozen, shelf)
            a = row["answer"]
            events.update(
                rows=1,
                actions=a["actions"],
                cells=a["cells"],
                lifted=a["lifted"],
                generated=a["emissions"],
                low=a["low"],
                unnamed=len(a["images"]),
                control=int(bool(a["controls"])),
            )
            events["stop_" + a["stop"]] += 1
            yield row


def transfer(joint, rows):
    # The original scorer handles stopped, exact image identity, including the
    # case where an image occurs but another mark is also emitted.
    queries, book = novel.study.requests(old.sweep.TRANSFER)
    blocks = []
    for req, addr in zip(queries, book["cases"], strict=True):
        assert req["digests"] == addr["pictures"]
        qs, docs = novel.study.images(joint, req)
        assert old.plan.same_ink(qs, docs, addr)
        marks = novel.study.marks(joint, req["article"], req["digests"])
        assert len(marks) == 2 and marks[0] != marks[1] and all(joint.known(g) is None for g in marks)
        visible = {}
        for (side, mode, erase), _, _ in novel.study.trials(joint, req):
            key = f"{req['rank']}/{side}/{mode}/{erase}"
            visible[side, mode, erase] = dict(writer=rows.pop(key)["answer"])
        assert len(visible) == 12
        blocks.append((req, addr, marks, visible))
    if rows or sha(novel.study.KEY) != read(novel.study.STUDY)["key"]:
        raise ValueError("Wrong transfer roster")
    return list(novel.evaluate(blocks, read(novel.study.KEY)))


def grades(arm, signatures):
    def outputs(suite):
        return {r["uid"]: r for r in load_rows(path(arm, suite), signatures[suite])}

    h, prior, _ = exam.controls()
    tests = exam.evaluate(exam.old.labels(h), prior, outputs("exam"), outputs("questions"))
    _, qs, _ = image.plan.books.projections(image.plan.transfer.SHEETS)
    books = list(
        image.joined(
            image.previous(), qs, image.former.sources(), outputs("illustrated"), outputs("search")
        )
    )
    unseen = transfer(old.plan.Sources().joint, outputs("transfer"))
    assert (len(tests), len(books), len(unseen)) == (6976, 4096, 2160)
    return dict(exam=tests, books=books, transfer=unseen)


def main(pin, arm):
    t = perf_counter()
    cg = src.bounds(8, False)
    dest = PUBLIC / (arm + "-reading.json")
    if dest.exists() or arm not in emit.VISUAL:
        raise ValueError("Need a new, registered reading")
    registry, reports = emit.check(TASK, pin)
    source = old.plan.Sources()
    frozen = old.pen.visual.Interpreter.load(read(src.PUBLIC.parent / "fit.json")["replay"])
    metadata = {}
    signatures = {}
    for suite in old.plan.SUITES:
        signal = reports[arm]["outputs"][suite]["file"]
        events = Counter()
        records = read_sheets(arm, suite, signal, registry, source, frozen, events)
        signatures[suite] = save_rows(path(arm, suite), records)
        assert events["rows"] == len(registry[suite])
        metadata[suite] = dict(events)
        print(suite, events["rows"], round(perf_counter() - t, 2), flush=True)
    ledgers = {k: save_rows(path(arm, k + "-grades"), v) for k, v in grades(arm, signatures).items()}
    cost = src.receipt(cg, t)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        dest,
        dict(
            freeze=pin,
            arm=arm,
            readings=signatures,
            events=metadata,
            ledgers=ledgers,
            code={k: sha(k) for k in CODE},
            cost=cost,
        ),
    )
    print("terminal", sha(dest), arm, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
