"""Read the uncut pictures once, preserving the two streams at every location."""

from collections import Counter
from time import perf_counter_ns as clock
from zipfile import ZipFile, ZIP_DEFLATED
import sys
import torch
from equisymbol import draft_reader as eye
from . import study as s
from .study import c


def main(pin):
    assert pin == s.MEDIA and torch.cuda.device_count() == 1
    t, b = s.begin(
        "ink",
        s.CODE,
        s.ROOT / "capture.py",
        s.up.ROOT / "media.py",
        c.check(s.up.file("media"), pin),
        c.check(c.BASE / "writing-hands/hands.json", s.EYE),
        *[
            "equisymbol/" + k + ".py"
            for k in (
                "stream_camera",
                "paired_capture",
                "paired_type",
                "visual_grid",
                "line_capture",
                "reading_switch",
                "visible_reply",
            )
        ],
    )
    rows, raw = s.cases()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()
    t0 = clock()
    camera = eye.load()
    torch.cuda.synchronize()
    restore = clock() - t0
    summaries = []
    stats = Counter()
    with ZipFile(s.streams("ink"), "x", compression=ZIP_DEFLATED, compresslevel=2) as z:
        done = set()
        for i, field, address in s.assign(rows):
            torch.cuda.synchronize()
            start = clock()
            try:
                value = eye.capture(camera, raw[address])
                captured = value.record()
                error = None
            except ValueError as exc:
                captured = None
                error = str(exc)
                stats[error] += 1
            torch.cuda.synchronize()
            ns = clock() - start
            if captured is not None:
                for packet in (value.ink, value.proposal):
                    h = c.digest(packet.payload)
                    if h not in done:
                        z.writestr(h, packet.payload)
                        done.add(h)
            summaries.append(
                dict(
                    index=i,
                    field=field,
                    source=address,
                    ns=ns,
                    draft=captured,
                    error=error,
                )
            )
            if len(summaries) % 64 == 0:
                print(
                    "streams",
                    len(summaries),
                    "missing",
                    sum(stats.values()),
                    flush=True,
                )
    assert len(summaries) == 464 and torch.cuda.max_memory_allocated() < 22.6 * (
        1 << 30
    )
    s.end(
        "ink",
        t,
        b,
        media=pin,
        camera=eye.HANDS,
        grid=eye.GRID,
        parameters=2019774,
        records=c.rows(s.lines("ink"), summaries),
        streams=c.sha(s.streams("ink")),
        restore_ns=restore,
        allocated=torch.cuda.max_memory_allocated(),
        n=len(summaries),
        errors=stats,
        camera_ns=sum(x["ns"] for x in summaries),
        gpu=torch.cuda.get_device_name(),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
