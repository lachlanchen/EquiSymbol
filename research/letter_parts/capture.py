"""From unmarked page images to physical inputs. The predictor receives one PNG.

The companion typed condition is built separately. Neither the location ledger
nor the publisher answer keys are opened.
"""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import torch
from equisymbol.letter_parts import marks, camera, eye
from equisymbol.paired_stream import PairedStrip
from . import learn, match, print_pages as photos, study as s
from .study import c

PACKETS = "eyes.zip"
READINGS = "readings.gz"
TRACES = "strips.gz"
BOTH = eye.MODES


def bindings():
    return [
        s.R / "capture.py",
        s.R / "match.py",
        s.R / "print_pages.py",
        s.R / "reserve.py",
        s.E / "camera.py",
        s.E / "marks.py",
        s.E / "eye.py",
        marks.FONT,
        "tests/test_letter_camera.py",
        "equisymbol/line_encoder.py",
        "radial/stream_tape.py",
        "radial/stream_actions.py",
        "equisymbol/paired_stream.py",
        "equisymbol/ink_translation/addresses.py",
        "equisymbol/visible_reply.py",
        *c.SURFACE,
    ]


def image_record(image, raw, sensor, save, target, counts):
    if c.digest(raw) != image:
        raise ValueError("Unexpected source PNG")
    try:
        at = perf_counter()
        result = sensor(raw)
    except camera.Unreadable as err:
        target.append(
            dict(source=image, error=str(err), packet=None, labels=None, trail=None)
        )
        counts["failures"] += 1
        return None
    elapsed = perf_counter() - at
    packet = result.stream.eqr
    if PairedStrip.loads(packet) != result.stream:
        raise ValueError("Failed to open both layers")
    key = save(packet)
    labels = marks.palette().show(result.stream.reading.cells)
    assert len(labels) == len(result.cuts)
    counts["lines"] += len(result.regions)
    counts["placed"] += sum(k is not None for k in result.cuts)
    counts["marks"] += len(labels)
    counts["seconds"] += elapsed
    target.append(
        dict(
            source=image, packet=key, labels=labels, error=None, trail=result.metadata()
        )
    )
    return key


def main(match_pin, print_pin):
    t, b = s.begin("capture", *bindings(), s.path("match"), s.path("print"))
    proof = s.read("match", match_pin)
    originals = s.read("print", print_pin)
    assert proof["population"] == originals["population"]
    assert proof["shared"] == match.joint(proof["flat"], proof["parts"])
    pop = s.read("population", proof["population"])
    roster = list(s.rows(originals, photos.ROSTER))
    assert len(roster) == originals["views"]
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    sensors = {k: camera.Camera(learn.restore(k, proof[k])[0]) for k in BOTH}
    watch = {k: Counter() for k in BOTH}
    bank = marks.palette()
    fields = []
    traces = []
    seen = set()
    since = perf_counter()

    def run(f):
        with ZipFile(s.file(originals, photos.PIXELS)) as z, ZipFile(
            f, "w", compression=ZIP_DEFLATED, compresslevel=1
        ) as out:

            def save(blob):
                return photos.push(out, seen, blob, "eqr")

            for i, view in enumerate(roster):
                for mode, sensor in sensors.items():
                    keys = {}
                    for which in photos.FIELDS:
                        key = view[which]
                        img = photos.contents(z, key, "png")
                        keys[which] = image_record(
                            key, img, sensor, save, traces, watch[mode]
                        )
                        traces[-1].update(
                            rank=view["rank"], kind=which, mode=mode, face=view["face"]
                        )
                    fields.append(
                        dict(
                            rank=view["rank"],
                            lang=view["lang"],
                            mode=mode,
                            face=view["face"],
                            **keys,
                        )
                    )
                if i == 0 or (i + 1) % 48 == 0:
                    print(
                        "camera",
                        i + 1,
                        len(roster),
                        len(seen),
                        round(perf_counter() - since, 2),
                        flush=True,
                    )

    # Build the typed condition only after reading all of the photographs.
    def both(f):
        run(f)
        with ZipFile(f, "a", compression=ZIP_DEFLATED, compresslevel=1) as out:
            for row in s.rows(pop, photos.r.PAGES):
                keys = {}
                for tag in photos.FIELDS:
                    stream = bank.typed(row[tag])
                    data = stream.eqr
                    assert PairedStrip.loads(data) == stream and len(stream) == len(
                        row[tag]
                    )
                    keys[tag] = photos.push(out, seen, data, "eqr")
                fields.append(
                    dict(
                        rank=row["rank"],
                        lang=row["lang"],
                        mode="typed",
                        face="",
                        **keys,
                    )
                )

    files = {
        PACKETS: c.install(s.W / PACKETS, both),
        READINGS: c.rows(s.W / READINGS, fields),
        TRACES: c.rows(s.W / TRACES, traces),
    }
    assert len(fields) == 5 * pop["passages"] and len(traces) == 8 * pop["passages"]
    print("captured", len(traces), len(fields), watch, flush=True)
    s.finish(
        "capture",
        t,
        b,
        files=files,
        match=match_pin,
        print=print_pin,
        palette=bank.signature(),
        population=proof["population"],
        counts=watch,
        frames=len(traces),
        fields=len(fields),
        unique=len(seen),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
