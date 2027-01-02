"""Find the first image discrepancy without a translation or target join."""

from collections import Counter
from io import BytesIO
import os
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image
from rapidfuzz.distance import Levenshtein

from tools.read_glyphs import Reader as Earlier
from equisymbol.coherent_reading.reader import Reader as Current
from equisymbol.ink_translation.reading import Input
from research.ink_translation import read, study as s
from research.ink_translation.study import c

NAME = "single-writer"
HERE = c.BASE / NAME
LOCAL = c.HOME / NAME
PLAN = "b28b8b00ca9756e9c21cc82ef2173cac336d1ae61bf4bad2fa0823302a510284"
VERIFY = "ae29266b256cd27bb85ab2c379c84f6c463cfc56c45d5dc0e874459c5b0b14ee"
INPUTS = "09fb8ea938f5ea06b7544ad4522d188f54ffb347bd4b05767b4d80eb7ab66ce8"


def result(pipe, packets, photo, ref):
    blob = {}
    with Image.open(BytesIO(photo), formats=("PNG",)) as image:
        r = read.read(packets, pipe, image, ref, blob.__setitem__, Counter(), "picture")
    packet = r["packet"]
    if packet is not None:
        data = blob[packet]
        assert c.digest(data) == packet
        seq = pipe.inspect(data)
        return r, (seq.paired.original, seq.paired.reading)
    assert not blob and r["status"] == "unread"
    return r, (None, None)


def compare(pipe, earlier, current, photo, expected):
    ref = bytes(expected["typed"]["marks"])
    assert ref and not expected["typed"]["edits"]
    base, a = result(pipe, earlier, photo, ref)
    app, b = result(pipe, current, photo, ref)
    for k in ("packet", "status", "marks", "runs", "edits", "letters"):
        assert base[k] == expected["picture"][k], (
            k,
            expected["panel"],
            expected["order"],
        )
    both = base["packet"] is not None and app["packet"] is not None

    def pool(x):
        return dict(
            sha=x["packet"],
            status=x["status"],
            cost=x["edits"],
            exact=x["edits"] == 0 and x["packet"] is not None,
        )

    row = dict(
        letters=len(ref),
        base=pool(base),
        application=pool(app),
        both=both,
        paired=both and base["packet"] == app["packet"],
        captured=both and a[0] == b[0],
        proposal=both and a[1] == b[1],
        english=both and base["marks"] == app["marks"],
        runs=both and app["runs"] == base["runs"],
        ready_runs=(
            base["status"] == app["status"] == "ready" and app["runs"] == base["runs"]
        ),
        run_edits=Levenshtein.distance(base["runs"], app["runs"]),
        mark_edits=Levenshtein.distance(base["marks"], app["marks"]),
        improved=app["edits"] < base["edits"],
        worse=app["edits"] > base["edits"],
    )
    if row["paired"]:
        assert row["captured"] and row["proposal"] and row["english"] and row["runs"]
    return row


def summary(rows):
    assert rows
    count = {
        k: sum(int(r[k]) for r in rows)
        for k in (
            "letters",
            "both",
            "paired",
            "captured",
            "proposal",
            "english",
            "runs",
            "ready_runs",
            "run_edits",
            "mark_edits",
            "improved",
            "worse",
        )
    }
    for key in ("base", "application"):
        count[key] = dict(
            edits=sum(r[key]["cost"] for r in rows),
            exact=sum(r[key]["exact"] for r in rows),
            statuses=dict(Counter(r[key]["status"] for r in rows)),
        )
    return dict(cases=len(rows), **count)


def main(pin):
    assert pin == VERIFY
    os.umask(0o077)
    clock = c.start()
    assert int(c.cost(clock)["memory.max"]) <= 4 << 30
    old = s.read("inputs", INPUTS)
    pics = s.read("photos", old["photos"])
    roster, fit, table = read.lineage(pics)
    pipe = Input(table)
    v = c.read(HERE / "verify.json", pin)
    assert v["verified"]
    records = list(c.consume(LOCAL / "ledger.gz", v["files"]["ledger.gz"]))
    pairs = [r for r in records if r["part"] == "translate-picture"]
    assert len(pairs) == 4
    cases = list(s.rows(old, read.PACKETS))
    received = {(r["panel"], r["order"]): r for r in cases}
    assert len(cases) == len(received)
    rows = []
    dest = HERE / "camera.json"
    assert not dest.exists()
    bindings = c.pins(
        [
            Path(__file__).relative_to(Path.cwd()),
            s.path("inputs"),
            s.path("photos"),
            s.path("reservation"),
            HERE / "verify.json",
            c.check(HERE / "optics.md", PLAN),
            Path("research/ink_translation/read.py"),
            Path("equisymbol/coherent_reading/reader.py"),
            Path("equisymbol/coherent_reading/installation.py"),
            Path("tools/read_glyphs.py"),
            Path("equisymbol/ink_translation/reading.py"),
        ]
    )
    sizes = {}
    with Earlier() as earlier, Current() as current:
        assert earlier.model == current.model == old["camera"]
        targets = dict(
            base=earlier.model, current=current.patch, automatic_tilt=current.rotate
        )
        for name, owner, archive, roster_file in read.offered(pics, roster):
            start = len(rows)
            with ZipFile(s.file(owner, archive)) as media:
                for z in s.rows(owner, roster_file):
                    base = received.pop((name, z["order"]))
                    assert base["photo"] == z["photo"]
                    photo = media.read(z["photo"] + ".png")
                    assert c.digest(photo) == z["photo"]
                    r = compare(pipe, earlier, current, photo, base)
                    if len(rows) < 4:
                        q = pairs[len(rows)]
                        assert name == "typeset" and q["i"] == z["order"]
                        assert q["input"] == r["base"]["sha"]
                        assert q["received"]["source"] == r["application"]["sha"]
                    rows.append(dict(panel=name, i=z["order"], source=z["photo"], **r))
            sizes[name] = summary(rows[start:])
            print(name, sizes[name], flush=True)
    assert not received
    sizes["first_four"] = summary(rows[:4])
    sizes["all"] = summary(rows)
    file = LOCAL / "camera.gz"
    key = c.rows(file, rows)
    assert file.stat().st_size < 64 << 20
    check = list(c.consume(file, key))
    assert rows == check and sizes["all"] == summary(check)
    cost = c.cost(clock)
    assert cost["memory.swap.peak"] == "0" and cost["wall_s"] < 600
    seal = c.save(
        dest,
        dict(
            stage="camera",
            verified=True,
            bindings=bindings,
            first_inputs_reproduced=4,
            files={file.name: key},
            cameras=targets,
            counts=sizes,
            cost=cost,
        ),
    )
    print(dest, seal, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
