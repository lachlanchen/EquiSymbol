"""Feed each camera the same pictures. No answer or DOM metadata in the forward path."""

from collections import Counter
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import sys

import torch
import numpy as np
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, png
from equisymbol import (
    stream_camera as visual,
    paper_reader as p,
    paper_search as app,
    turn_reader as model,
)
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import print_run
from research.printed_lines import delivery
from . import study as s, render, select
from .study import c

ARM = ("region", "stream", "typed", "displaced")
CLEAN = "clean"
LOG = "replies.jsonl.gz"
MEDIA = "results.zip"
SOURCES = (
    "stream_camera",
    "turn_reader",
    "marked_support",
    "reading_session",
    "page_flow",
    "turn_attention",
    "visible_reply",
    "line_capture",
    "line_encoder",
    "line_alphabet",
    "paper_search",
    "visual_dialogue/print_run",
    "window_system",
    "uncertain_page",
    "page_reflow",
)
ROOT = c.HOME / "marked-evidence/root"


def bindings(pin):
    return [
        *delivery.release(),
        c.check(s.path("render"), pin),
        c.check(ROOT / "reader.json", p.ROOT),
        *[f"equisymbol/{m}.py" for m in SOURCES],
        "radial/stream_folio.py",
        s.R / "render.py",
        s.R / "select.py",
        s.R / "emit.py",
    ]


def native(device, graphs=False):
    base = model.Reader.load(sha256=p.ROOT, root=ROOT, device=device, graphs=graphs)
    reader = visual.Reader.load(device=device, shared=base)
    assert reader.base is base and reader.sensor.release == app.LINE
    return base, reader


def picture(archive, item):
    if item["error"]:
        return None
    blob = archive.read(item["sha"])
    assert c.digest(blob) == item["sha"]
    return blob


def request_set(pin):
    document = s.read("render", pin)
    assert document["verified"]
    source = s.read("source", document["source"])
    rows = list(s.rows(source, select.SOURCES))
    assert len(rows) == source["pages"]
    n = len(rows)

    def samples():
        for item in rows:
            yield item, "clean", CLEAN, item["passage"], item["questions"]
        images = list(s.rows(document, render.ADDRESSES))
        assert len(images) == n * len(render.VIEWS)
        with ZipFile(s.file(document, render.MEDIA)) as archive:
            for layer, face in enumerate(render.VIEWS):
                for j, item in enumerate(rows):
                    shot = images[layer * n + j]
                    other = images[layer * n + item["partner"]]
                    assert shot["id"] == item["id"] and (
                        shot["view"],
                        shot["index"],
                    ) == (face, j)
                    assert (
                        other["id"] == rows[item["partner"]]["id"]
                        and other["view"] == face
                    )
                    page, q0, q1 = map(lambda f: picture(archive, f), shot["images"])
                    donor = picture(archive, other["images"][0])
                    for r in range(len(ARM)):
                        arm = ARM[(j + layer + r) % len(ARM)]
                        yield (
                            item,
                            face,
                            arm,
                            donor if arm == "displaced" else page,
                            item["questions"] if arm == "typed" else [q0, q1],
                        )

    return samples(), source


def stamp(value):
    return None if value is None else c.digest(value)


def encoded(tape, add, *, display=False):
    tape = tape.strip_labels()
    packet = Carrier.make(lexicon(), tape)
    if packet.corrections or packet.ink != tape:
        raise ArithmeticError("Lossy visual projection")
    out = dict(
        sha=add(packet.payload, True),
        marks=len(tape),
        unknown=len(packet.unidentified),
        text=None if packet.unidentified else "".join(packet.characters),
    )
    if display:
        card, boxes = print_run.proof(tape)
        out.update(image=add(png(card)), boxes=boxes)
    return out


def packet(step, add, observed=None):
    field = step.observation.original
    n = len(field)
    boxes = field.region(0, n)
    data = field.stream(0, n, proposed=True)
    query = Folio(step.observation.question.cells[-step.question :])
    out = step.output
    original, read = out.packets()
    if out.word is None:
        assert 0 <= out.left < out.right <= n
        assert out.visible.cells == data.cells[out.left : out.right]
        assert out.source == field.stream(out.left, out.right)
        assert out.boxes == (None if boxes is None else boxes[out.left : out.right])
    else:
        assert (
            out.boxes is None
            and out.left is None
            and out.right is None
            and original.payload == read.payload
        )
    if observed is not None:
        assert observed.visual == query
    return dict(
        stop="complete",
        query_cuts=None
        if observed is None
        else add(np.asarray(observed.boxes, "<i4").tobytes(), True),
        page=encoded(data, add),
        cuts=add(np.asarray(boxes, "<i4").tobytes(), True)
        if boxes is not None
        else None,
        question=encoded(query, add),
        answer=encoded(out.visible, add, display=True),
        original=encoded(out.source, add, display=True),
        boxes=out.boxes,
        start=out.left,
        end=out.right,
        word=out.word,
        probability=out.probability,
        turn=step.turns,
        previous=step.previous,
    )


def run_case(reader, item, face, arm, source, qs, add, sync):
    key = dict(
        id=item["id"],
        position=item["ordinal"],
        view=face,
        arm=arm,
        source=stamp(source),
        questions=list(map(stamp, qs)),
    )
    assert len(qs) == 2
    session = None
    error = None
    events = []
    sync()
    begin = perf_counter()
    try:
        if source is None:
            raise ValueError("Absent source picture")
        session = reader.open(source)
    except ValueError as exc:
        error = str(exc)
    sync()
    opened = perf_counter() - begin
    for q in qs:
        tic = perf_counter()
        if error is None:
            try:
                if q is None:
                    raise ValueError("No question")
                step = session.ask(q)
                assert step.turns == len(events) + 1
                result = packet(step, add, getattr(session, "last_picture", None))
            except ValueError as exc:
                error = str(exc)
        if error is not None:
            result = dict(stop="unavailable", message=error)
        sync()
        events.append(result | dict(seconds=perf_counter() - tic))
    return key | dict(
        events=events, open_seconds=opened, seconds=perf_counter() - begin
    )


def main(pin):
    t, b = s.begin("read", *bindings(pin), gpu=True)
    feed, source = request_set(pin)
    board = s.energy.energy()
    clock = perf_counter()
    base, new = native("cuda:0", True)
    torch.cuda.synchronize()
    opened = perf_counter() - clock
    written = set()
    n = Counter()
    with ZipFile(s.W / MEDIA, "x", allowZip64=True) as archive:

        def add(data, small=False):
            code = c.digest(data)
            if code not in written:
                archive.writestr(
                    code, data, compress_type=ZIP_DEFLATED if small else ZIP_STORED
                )
                written.add(code)
            return code

        def responses():
            for i, (row, view, arm, page, questions) in enumerate(feed):
                system = base if arm in ("region", CLEAN) else new
                trial = run_case(
                    system, row, view, arm, page, questions, add, torch.cuda.synchronize
                )
                n["sessions"] += 1
                n.update(v["stop"] for v in trial["events"])
                if i % 32 == 31:
                    print(
                        i + 1,
                        view,
                        dict(n),
                        round(perf_counter() - clock, 1),
                        flush=True,
                    )
                    assert (s.W / MEDIA).stat().st_size < 6600 << 20
                yield trial

        code = c.rows(s.W / LOG, responses())
    assert n["sessions"] == source["pages"] * 9
    files = {LOG: code, MEDIA: c.sha(s.W / MEDIA)}
    s.finish(
        "read",
        t,
        b,
        board=board,
        render=pin,
        counts=n,
        blobs=len(written),
        files=files,
        model=p.ROOT,
        camera=app.LINE,
        restore=opened,
    )


if __name__ == "__main__":
    main(sys.argv[1])
