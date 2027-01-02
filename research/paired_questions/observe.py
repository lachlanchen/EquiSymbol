"""Single pass through the released camera. Question aliases remain sealed."""

from collections import Counter
from time import perf_counter
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from equisymbol.coherent_reading.reader import Reader
from equisymbol.coherent_reading import installation
from research.written_numbers.observe import inspect_photo, reading
from equisymbol.paired_stream import PairedStrip
from research.answer_runs.course import tapes
from tools import read_glyphs
from . import panel, study as s
from .study import c

SHOTS = "camera.zip"
OBSERVED = "views.gz"
CODE = [
    "tools/read_glyphs.py",
    *(p.relative_to(read_glyphs.ROOT) for p in read_glyphs.ENGINE),
    "equisymbol/column_reading/scan.py",
    "equisymbol/coherent_reading/reader.py",
    "equisymbol/coherent_reading/installation.py",
    "equisymbol/coherent_reading/bundle.py",
    "research/answer_runs/course.py",
    *panel.CODE,
    "research/written_numbers/observe.py",
    s.R / "observe.py",
]


def main(pin):
    t, b = s.begin("observe", *CODE, c.check(s.path("panel"), pin))
    doc = s.read("panel", pin)
    tape = tapes()
    stats = {k: Counter() for k in s.LANGS}
    print("starting single camera", flush=True)
    start = perf_counter()
    with Reader() as eye, ZipFile(s.file(doc, panel.PIXELS)) as pics:
        model, patch = eye.model, eye.patch
        loaded = perf_counter()
        seen = set()
        logs = []

        def run(f):
            with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
                for i, req in enumerate(s.rows(doc, panel.QUESTIONS)):
                    ctr = stats[req["corpus"]]
                    row = {
                        k: req[k]
                        for k in (
                            "key",
                            "corpus",
                            "group",
                            "instance",
                            "picture",
                            "typed",
                        )
                    }
                    original = panel.contents(pics, req["typed"], "eqr")
                    assert panel.push(z, seen, original, "eqr") == req["typed"]
                    ts, nt = reading(tape, original)
                    assert len(ts) == len(req["text"])
                    ctr.update(
                        typed=len(ts),
                        exact_typed=int(ts == req["text"]),
                        unknown_typed=nt,
                        missing_typed_fields=int(nt > 0),
                    )
                    row.update(typed_print=ts, view=None, observed=None, evidence=None)
                    if not req["picture"]:
                        row["status"] = "font"
                    else:
                        raw = panel.contents(pics, req["picture"], "png")
                        try:
                            payload, geo = inspect_photo(eye, raw)
                        except ValueError as err:
                            row.update(status="camera", error=c.digest(str(err)))
                        else:
                            link = panel.push(z, seen, payload, "eqr")
                            assert len(PairedStrip.loads(payload)) == len(geo["cuts"])
                            read, n = reading(tape, payload)
                            row.update(
                                view=link, observed=read, evidence=geo, status="read"
                            )
                            ctr.update(
                                pictured=len(read),
                                exact_page=int(read == req["text"]),
                                same=int(read == ts),
                                unknown_image=n,
                                missing_image_fields=int(n > 0),
                            )
                    logs.append(row)
                    ctr[row["status"]] += 1
                    if not i % 50:
                        print(
                            "read",
                            i + 1,
                            len(seen),
                            round(perf_counter() - loaded, 2),
                            flush=True,
                        )

        files = {SHOTS: c.install(s.W / SHOTS, run)}
        end = perf_counter()
    files[OBSERVED] = c.rows(s.W / OBSERVED, logs)
    assert len(logs) == doc["questions"] == s.COUNT
    print(stats, round(end - loaded, 2), flush=True)
    s.finish(
        "observe",
        t,
        b,
        panel=pin,
        files=files,
        counts=stats,
        members=len(seen),
        browser=installation.BROWSER,
        engine=model,
        patch=patch,
        time=dict(load=loaded - start, seconds=end - loaded),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
