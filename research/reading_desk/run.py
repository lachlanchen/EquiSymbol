"""Switch between independent readings and conversations, without looking at answers."""

from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys

import torch
from equisymbol import sightline_model as app
from equisymbol.visual_dialogue import (
    ink,
    open_sheet,
    reading_notebook as nb,
    banded_page,
)
from research.open_sheet import emit
from research.reading_field import fetch
from research.visual_dialogue import responses
from research.train_stream_corpus import energy
from . import study as s
from .study import c, old


def save(z, seen, item, dt):
    return dict(
        grid=item.grids,
        positions=item.turn.result.prompt_positions,
        reused=item.turn.result.reused,
        follow=item.turn.result.follow,
        time_s=dt,
        limit=item.limit,
        **responses.archive(z, seen, item.answer),
    )


@torch.inference_mode()
def verify(cache, selector, r, entry, question):
    branch = cache._state
    cut = branch.root
    if not nb.same_bits(cut, selector._past):
        raise ArithmeticError("Independent prefix changed")
    mem = cache.storage()
    if branch.history is not None:
        for view, live in zip(nb.tensors(cut), nb.tensors(branch.history), strict=True):
            if view.data_ptr() != live.data_ptr() or view.stride() != live.stride():
                raise ArithmeticError("Wrong cache view")
        if not entry.turn.result.follow:
            prompt, _ = open_sheet.request(
                r.proc,
                cut.content.planes[0],
                r.inspect(question),
                document=True,
                sight=False,
            )
            if not (
                prompt.ids + entry.answer.feedback[:-1] == branch.history.content.ids
                and len(branch.history.content.planes) == 1
                and branch.history.content.planes[0] is cut.content.planes[0]
            ):
                raise ArithmeticError("Unexpected history in an independent request")
    return dict(memory=mem, checked_bytes=selector.storage.bytes)


def trial(reader, source, questions, z, seen, clock=old.d.NOW):
    log = {}
    start = clock()
    with open_sheet.open_page(reader, source) as check:
        prepared = clock() - start

        def plain(label, question):
            start = clock()
            reply = check.ask(question)
            dt = clock() - start
            log[label] = save(z, seen, reply, dt)

        first, last = questions
        plain("last_control", last)
        plain("first_control", first)
        book = nb.Notebook(reader)

        def call(label, q, carry=False):
            start = clock()
            packet = (
                book.ask(q, follow=True, limit=48)
                if carry
                else book.ask(q, page=source, document=True)
            )
            dt = clock() - start
            out = packet.reply
            assert out.turn.lexical and out.turn.result.request == q
            log[label] = save(z, seen, out, dt) | verify(book, check, reader, out, q)

        call("first", first)
        if book.history is not None:
            call("why", s.QUESTION, True)
        call("last", last)
        call("again", first)
        book.close()
        assert not book.storage()["bytes"]
        return dict(
            steps=log,
            control_open_s=prepared,
            columns=check.storage.prefix,
            prefix_bytes=check.storage.bytes,
        )


def main(plan, proof):
    t, b = s.begin("run", True)
    if (plan, proof) != (s.P, s.L) or s.OUTPUT.exists():
        raise ValueError("Check registration and destination")
    b |= s.model_pins() | c.pins(
        [s.R / "run.py", s.R / "__init__.py", old.path("proof")]
    )
    items, _ = old.requests()
    pages = s.select(items)
    assert len(pages) == s.N
    pictures = emit.originals(items)
    keep = {p[0]["rgb"] for p in pages}
    pictures = {h: raw for h, raw in pictures.items() if h in keep}
    s.W.mkdir(parents=True, exist_ok=True)
    marks = set()
    rows = []
    board = [energy([0])]
    with TemporaryDirectory(dir=s.W) as tmp:
        work = s.Path(tmp) / "release"
        work.mkdir()
        t0 = perf_counter()
        with app.opened() as base, ZipFile(work / s.INK, "x") as z:
            reader = banded_page.extend(base)
            assert (
                reader.about["revision"] == fetch.spec()["revision"]
                and reader.about["adapter_sha256"] is None
            )
            restore = old.d.NOW() - t0
            board.append(energy([0]))
            for i, p in enumerate(pages):
                h = p[0]["rgb"]
                t0 = old.d.NOW()
                source = reader.inspect(pictures.pop(h))
                scan = old.d.NOW() - t0
                assert ink.visual_hash(source.picture()) == h
                chosen = (p[0], p[-1])
                report = trial(
                    reader, source, [q["question"] for q in chosen], z, marks
                )
                row = dict(
                    i=i,
                    rgb=h,
                    scan_s=scan,
                    indices=[x["index"] for x in chosen],
                    **report,
                )
                rows.append(row)
                print(
                    "checked", i + 1, "pages", round(c.cost(t)["wall_s"], 2), flush=True
                )
            model = dict(
                reader.about,
                load_s=restore,
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
            )
            assert model["allocated"] <= s.BUDGET
            board.append(energy([0]))
        assert not pictures
        c.rows(work / s.DATA, rows)
        files = {k: c.sha(work / k) for k in (s.DATA, s.INK)}
        c.verify(b)
        work.rename(s.OUTPUT)
    s.publish(
        "run",
        t,
        b,
        pages=len(rows),
        unique_packets=len(marks),
        model=model,
        board=board,
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
