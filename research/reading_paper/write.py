"""One request at a time. Only image fields reach either optical path."""

from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import sys
import torch

from equisymbol.reading_on import checkpoint, pigment
from . import optical, study as s
from .study import c, o

FILES = "replies.zip"
CALLS = "calls.gz"


def cases(opt):
    roster, _, written, _ = s.unpack(opt["audit"])
    registrations = iter(c.consume(s.W / optical.FILE, opt["files"][optical.FILE]))
    for key, p, q, batch in s.paired(roster, written):
        row = next(registrations)
        assert key == row["key"] and row["batch"] == batch
        if key["i"] >= s.SAMPLES:
            continue
        strips = tuple(s.release.emit(v)[0] for v in (p, q))
        pictures = tuple(s.coloured(v)[0] for v in (p, q))
        assert [c.digest(v) for v in pictures] == [
            x["image"] for x in row["views"]["colour"]
        ]
        yield row, strips, pictures
    assert [x["index"] for x in registrations] == list(range(320))


def main(pin):
    t, b = s.start(
        "write",
        s.path("optical"),
        s.R / "write.py",
        s.R / "optical.py",
        o.S / "checkpoint.py",
        gpu=True,
    )
    opt = s.read("optical", pin)
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    start = perf_counter()
    net = checkpoint.load("cuda", arm="follow", pin=opt["audit"])
    reader = pigment.Reader(net)
    from equisymbol.reading_on.print_grid import engine

    engine()
    torch.cuda.synchronize()
    load_s = perf_counter() - start
    records = []

    def pack(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
            for i, (row, tapes, images) in enumerate(cases(opt)):
                for scene in s.SCENES:
                    args = (
                        tapes if scene == "anonymous" else tuple(map(s.image, images))
                    )
                    torch.cuda.synchronize()
                    now = perf_counter()
                    try:
                        result = (
                            reader.read(*args)
                            if scene == "registered"
                            else net.read(*args, compose=True)
                        )
                    except ValueError as e:
                        if scene == "anonymous":
                            raise
                        error = str(e)
                        result = None
                    torch.cuda.synchronize()
                    ms = 1000 * (perf_counter() - now)
                    record = dict(key=row["key"], scene=scene, ms=ms)
                    if result is None:
                        record.update(error=error)
                    else:
                        folder = f"{i:03}/{scene}/"
                        for name, payload in result.files.items():
                            z.writestr(folder + name, payload)
                        record.update(
                            folder=folder, report=c.digest(result.files["reading.json"])
                        )
                    records.append(record)
                if (i + 1) % 16 == 0:
                    print(
                        "reading", i + 1, round(perf_counter() - start, 2), flush=True
                    )

    files = {FILES: c.install(s.W / FILES, pack)}
    assert len(records) == 2 * s.SAMPLES * len(s.SCENES)
    files[CALLS] = c.rows(s.W / CALLS, records)
    s.publish(
        "write",
        t,
        b,
        optical=pin,
        audit=opt["audit"],
        model=net.stamp,
        files=files,
        requests=len(records),
        load_s=load_s,
        device=torch.cuda.get_device_name(),
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
