"""Six fixed visual treatments with a single language system."""

import sys
from collections import Counter
from time import perf_counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import torch

from equisymbol import stream_camera as visual, turn_reader as body, paper_search
from research.stream_camera import emit as lens
from research.turn_memory import emit as old
from . import study as s, reserve
from .study import c, tm

RECORD = "exchange/observations.jsonl.gz"
Z = "exchange/stream.zip"


def setup(arm):
    if arm not in s.ARMS:
        raise ValueError("No such treatment")
    return arm in ("page", "lines", "displaced"), arm in (
        "question",
        "lines",
        "displaced",
    )


def digest(x):
    return None if x is None else c.digest(x)


def run(base, reader, arm, case, add, sync):
    row, source, page, questions = case
    left, right = setup(arm)
    sync()
    start = perf_counter()
    session = error = None
    try:
        if page is None:
            raise ValueError("Absent picture")
        if left:
            inquiry = reader.open(page)
            session = inquiry.base
        else:
            session = base.open(page)
            inquiry = visual.Inquiry(reader.sensor, session, None)
    except ValueError as e:
        error = "source/" + str(e)
    sync()
    capture = perf_counter() - start
    events = []
    for question in questions:
        begin = perf_counter()
        if error is None:
            try:
                if question is None:
                    raise ValueError("No printed question")
                step = (inquiry if right else session).ask(question)
                step.output.packets()
            except ValueError as e:
                inquiry.reset()
                result = dict(stop="unavailable", message="question/" + str(e))
            else:
                sync()
                done = perf_counter() - begin
                result = lens.packet(step, add, inquiry.last_picture if right else None)
                result.update(reply_time=done, combined=step.combined)
        else:
            result = dict(stop="unavailable", message=error)
        sync()
        events.append(result | dict(seconds=perf_counter() - begin))
    return dict(
        arm=arm,
        index=row["index"],
        group=row["group"],
        domain=row["domain"],
        source=source,
        picture=digest(page),
        questions=list(map(digest, questions)),
        capture=capture,
        events=events,
    )


def bindings():
    return [
        s.path("sources"),
        s.R / "reserve.py",
        s.R / "emit.py",
        tm.R / "emit.py",
        tm.W / body.MANIFEST,
        "research/stream_camera/emit.py",
        "equisymbol/visual_dialogue/print_run.py",
        "equisymbol/turn_reader.py",
        "equisymbol/visible_reply.py",
        "equisymbol/window_system.py",
        "equisymbol/stream_camera.py",
        "equisymbol/line_capture.py",
        "equisymbol/line_encoder.py",
        "equisymbol/paper_search.py",
        c.check(paper_search.ENGINE, paper_search.LINE),
        "tests/test_photographed_turns.py",
    ]


@torch.inference_mode()
def main(pin):
    start = s.start("read", *bindings(), gpu=True)
    feed = s.read("sources", pin)
    rows = reserve.roster(feed)
    oldrun = tm.read("read-motion", s.CONTROL)
    motion = tm.read("release", s.MOTION)
    assert motion["verified"] and motion["arm"] == oldrun["arm"] == "motion"
    meter = perf_counter()
    device = "cuda:0"
    base = body.Reader.load(sha256=motion["reader"], device=device, graphs=True)
    reader = visual.Reader(base, visual.camera(device))
    torch.cuda.synchronize()
    opening = perf_counter() - meter
    warm = old.warmup(base)
    stats = {}
    written = set()
    with TemporaryDirectory(dir=s.W) as tmp:
        location = Path(tmp) / "exchange"
        location.mkdir()
        with ZipFile(location / "stream.zip", "x", allowZip64=True) as out, ZipFile(
            s.file(feed, reserve.ZIP)
        ) as z:

            def add(data, small=False):
                key = c.digest(data)
                if key not in written:
                    out.writestr(
                        key, data, compress_type=ZIP_DEFLATED if small else ZIP_STORED
                    )
                    written.add(key)
                return key

            def responses():
                for arm in s.ARMS:
                    cc = Counter()
                    initial = perf_counter()
                    for n, x in enumerate(reserve.inputs(rows, z, arm)):
                        event = run(base, reader, arm, x, add, torch.cuda.synchronize)
                        cc.update(k["stop"] for k in event["events"])
                        yield event
                        if n % 100 == 99:
                            print(
                                arm,
                                n + 1,
                                dict(cc),
                                round(perf_counter() - initial, 2),
                                flush=True,
                            )
                    stats[arm] = dict(counts=cc, wall=perf_counter() - initial)

            files = {RECORD: c.rows(location / "observations.jsonl.gz", responses())}
        files[Z] = c.sha(location / "stream.zip")
        assert not (s.W / "exchange").exists()
        location.rename(s.W / "exchange")
    s.finish(
        "read",
        start,
        files=files,
        source=pin,
        control=s.CONTROL,
        reader=motion["reader"],
        parameters=sum(w.numel() for w in reader.sensor.network.parameters()),
        weights=oldrun["weights"],
        line_weights=paper_search.LINE,
        warm=warm,
        opening=opening,
        unique=len(written),
        stats=stats,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
