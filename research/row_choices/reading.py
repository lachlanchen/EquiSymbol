"""Read the holdout photographs, text and replacements through the original engine."""

import base64
from collections import Counter
from contextlib import contextmanager
import subprocess
import json
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo

from research.open_reading import study as old, driver, emit, reserve as r
from . import study as s, pack
from .study import c


@contextmanager
def session(doc, earlier):
    args = [
        "node",
        "--experimental-global-webcrypto",
        old.R / "node.cjs",
        s.file(doc, pack.paths(doc["model"])),
        old.file(earlier, driver.ENGINE),
        json.dumps(doc["model"]),
    ]
    with subprocess.Popen(
        [str(x) for x in args], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as child:
        try:
            stats = json.loads(child.stdout.readline())
            if not stats["online"]:
                raise ValueError("Reader not available")

            def ask(record):
                child.stdin.write(json.dumps(record).encode() + b"\n")
                child.stdin.flush()
                raw = child.stdout.readline()
                if not raw:
                    raise RuntimeError("Reader process exited")
                return json.loads(raw)

            yield stats, ask
            child.stdin.close()
            if child.wait(timeout=60):
                raise RuntimeError(f"Reader failed {child.returncode}")
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=30)


def main(pin, *, control=False):
    stage, source, prefix = (
        ("reread", "repack", "control.") if control else ("reading", "pack", "")
    )
    ink, log = prefix + emit.INK, prefix + emit.LOG
    t, b = s.begin(
        stage,
        s.R / "reading.py",
        s.R / "pack.py",
        s.path(source),
        s.R / "reread.py",
        old.R / "emit.py",
        old.R / "reserve.py",
        *driver.SOURCES,
        c.check(old.path("export"), s.OLD),
    )
    model = s.follow(source, pin)
    earlier = old.read("export", s.OLD)
    panel, rows, pages = emit.plan(earlier)
    counts = Counter()
    seen = set()
    files = {}
    with session(model, earlier) as (load, ask), ZipFile(
        old.file(panel, r.PAGES)
    ) as images, ZipFile(s.W / ink, "x") as out:
        tic = perf_counter()

        def run():
            for p in rows:
                for arm in old.FORMS:
                    for i in range(2):
                        rec = emit.send(ask, images, emit.address(p, i, arm), pages)
                        raw = rec.pop("eqr", None)
                        if raw:
                            data = base64.b64decode(raw, validate=True)
                            key = rec["packet"] = c.digest(data)
                            if key not in seen:
                                out.writestr(ZipInfo(key + ".eqr"), data)
                                seen.add(key)
                        assert bool(raw) == (rec["status"] == "chosen")
                        counts[rec["status"]] += 1
                        if counts.total() % 24 == 0:
                            print(
                                "browser",
                                p["lang"],
                                counts.total(),
                                len(rows) * 6,
                                round(perf_counter() - tic, 2),
                                flush=True,
                            )
                        yield rec

        files[log] = c.rows(s.W / log, run())
    assert counts.total() == len(rows) * 6
    files[ink] = c.sha(s.W / ink)
    s.finish(
        stage,
        t,
        b,
        export=pin,
        source=source,
        ink=ink,
        log=log,
        reservation=earlier["reservation"],
        runtime=load,
        counts=counts,
        files=files,
        expected=counts.total(),
        packets=len(seen),
        engine=earlier["parts"]["engine"],
        sha=model["model"]["sha"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
