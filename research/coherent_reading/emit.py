"""Original visual questions from four published studies through one reader."""

from collections import Counter
from io import BytesIO
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo

from PIL import Image
from equisymbol.coherent_reading.reader import Reader
from . import study as s
from .study import c

LOG = "readings.jsonl.gz"
PICTURES = "layers.zip"
TOTAL = 758 + 192 + 768 + 96


def get(z, k):
    data = z.read(k + ".png")
    assert c.digest(data) == k
    return data


def cases():
    for part, name in (
        ("upright", "open-reading"),
        ("traditional", "script-twins"),
        ("tilted", "slanted-print"),
        ("support", "evidence-pass"),
    ):
        doc = s.original(name + "/reservation")
        label = (
            "pages.zip"
            if part == "support"
            else "slants.zip"
            if part == "tilted"
            else "prints.zip"
        )
        with ZipFile(c.check(c.HOME / name / label, doc["files"][label])) as src:
            for row in doc["cases"]:
                if part == "support":
                    yield dict(part=part, **row), get(src, row["p"]), get(src, row["q"])
                    continue
                if part == "tilted":
                    p, u, v = (p["sha"] for p in row["inputs"])
                    q = [u, v]
                else:
                    p = row["page_png"]
                    q = [item["png"] for item in row["questions"]]
                assert len(q) == 2
                for side, k in enumerate(q):
                    yield (
                        dict(
                            part=part,
                            pid=row["pid"],
                            side=side,
                            lang=row["lang"],
                            group=row["group"],
                            p=p,
                            q=k,
                        ),
                        get(src, p),
                        get(src, k),
                    )
    doc = s.original("museum-screens/reservation")
    files = {
        r["id"]: c.check(c.HOME / "museum-screens" / (r["id"] + ".png"), r["file"])
        for r in doc["sources"]
    }
    for row in doc["sources"]:
        meta = c.read(c.HOME / "museum-screens" / (row["id"] + ".json"), row["capture"])
        assert meta["file"] == row["file"]
        for side, text in enumerate(row["queries"]):
            for donor in (False, True):
                pid = row["donor" if donor else "id"]
                data = files[pid].read_bytes()
                yield (
                    dict(
                        part="museum",
                        id=row["id"],
                        pid=pid,
                        lang=row["lang"],
                        donor=donor,
                        side=side,
                        p=c.digest(data),
                        q=c.digest(text.encode()),
                    ),
                    data,
                    text,
                )


def open_ink(data):
    if isinstance(data, str):
        return data
    with Image.open(BytesIO(data)) as im:
        assert im.format == "PNG" and not im.getexif().get(274)
        return im.convert("RGBA")


def put(archive, seen, layer):
    k = c.digest(layer)
    if k not in seen:
        archive.writestr(ZipInfo(k + ".eqr"), layer)
        seen.add(k)
    return k


def emit(reader, archive, packets, tally, start):
    for ordinal, (key, p, q) in enumerate(cases()):
        page, query = open_ink(p), open_ink(q)
        record = dict(index=ordinal, case=key)
        before = perf_counter()
        try:
            ans = reader.read(page, query)
        except ValueError as exc:
            record.update(error=str(exc), seconds=perf_counter() - before)
            tally["no_answer"] += 1
        else:
            record.update(
                seconds=perf_counter() - before,
                result=ans.record,
                layer=put(archive, packets, ans.eqr),
            )
            assert ans.record["eqr_sha256"] == record["layer"]
            at = perf_counter()
            again = reader.read(ans.eqr)
            record.update(
                reentry=perf_counter() - at,
                second=put(archive, packets, again.eqr),
                seen_text=again.text,
            )
            tally["reply"] += 1
            tally["repeated"] += int(ans.eqr == again.eqr and ans.text == again.text)
        tally["n"] += 1
        if tally["n"] % 48 == 0:
            print(tally["n"], key["part"], round(perf_counter() - start, 2), flush=True)
        yield record


def main(pin):
    from equisymbol.coherent_reading.restore import ordered

    t, b = s.begin(
        "outputs", s.R / "emit.py", s.E / "restore.py", c.check(s.path("export"), pin)
    )
    info = s.read("export", pin)
    packets = set()
    tally = Counter()
    files = {}
    before = perf_counter()
    with Reader(ordered(s.update(info))) as reader:
        restore = perf_counter() - before

        def fill(fd):
            with ZipFile(fd, "w") as archive:
                files[LOG] = c.rows(
                    s.W / LOG, emit(reader, archive, packets, tally, before)
                )

        files[PICTURES] = c.install(s.W / PICTURES, fill)
    assert tally["n"] == TOTAL
    s.finish(
        "outputs",
        t,
        b,
        export=pin,
        cases=TOTAL,
        packets=len(packets),
        tallies=dict(tally),
        restore_s=restore,
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
