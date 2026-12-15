"""Compare the original measured batch with the full public command and cached calls."""

from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
import resource
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import fitz
from radial.ilm import calibrated as live, ink, matching
from radial.stream_folio import Folio
from radial.stream_ink_sheet import unpack
from research.read_ilm_matching import (
    HOME,
    book,
    enrolled,
    FACES,
    DEST,
    sealed,
    sha,
    write,
    read,
    check,
    digest,
    unpack as records,
)

OUT = HOME.parent / "cli.json"
PLAN = HOME.parent / "deployment.md"


def frames(archive, requests, idx, face):
    other = {}
    picture = None
    for j, r in enumerate(requests):
        source = r["images"][face]
        raw = archive.read(source["ink"] + ".png")
        reel = Folio.read(raw)
        check(
            reel.fingerprint == source["ink"]
            and digest(raw) == source["frame"]
            and digest(ink.key(reel.cells).tobytes()) == source["measure"],
            "frame",
        )
        if j == idx:
            picture = raw
            continue
        for cell in reel.cells:
            other.setdefault(bytes(ink.measure(cell)[: matching.MEASURED]), cell)
    return picture, Folio(tuple(other[k] for k in sorted(other)))


def duration(f, key, support):
    first = None
    timings = []
    for j in range(6):
        start = perf_counter()
        shot = f.read([key], support=support, together=bool(support))
        timings.append(perf_counter() - start)
        if j:
            check(shot == first, "variable choice")
        else:
            first = shot
    return first, dict(first=timings[0], repeat=timings[1:], median=statistics.median(timings[1:]))


def case(path, split, face, method, file, field, ink_id, cmd, key, extras, request, expected):
    args = [
        sys.executable,
        "-m",
        "radial.ilm.calibrated",
        "--source-image",
        str(file),
        *cmd,
        "--output",
        str(path),
    ]
    begin = perf_counter()
    completed = subprocess.run(args, check=True, stdout=subprocess.PIPE, timeout=90)
    wall = perf_counter() - begin
    doc = json.loads(completed.stdout)
    check(doc == read(path / "reply.json"), "serialized")
    shot, times = duration(field, key, extras)
    response = shot.replies[0]
    check(
        doc["source"] == response.source == ink_id
        and doc["request"] == response.request == request["images"][face]["ink"],
        "source or query identity",
    )
    check(
        doc["weights"] == live.READERS["fixed"]
        and doc["palette"] == live.BRIDGE
        and doc["mode"] == "align",
        "runtime",
    )
    check(doc["measured"] == shot.measured and doc["projected"] == shot.projected, "sensor replay")
    check((doc["collection"] is None) == (method == "align"), "mode agreement")
    result = dict(
        split=split,
        face=face,
        mode=method,
        positive=request["positive"],
        source=ink_id,
        question=doc["request"],
        projection=shot.projected,
        seconds=doc["seconds"],
        wall=wall,
        cache=times,
    )
    files = {}
    positions = []
    drift = 0.0
    for j, label in enumerate(["first", "second"]):
        q = getattr(response, label)
        s = doc[label]
        reference = expected["parts"][j]
        check(q.verify(field.tape), "source bind")
        check(
            q.probability == s["probability"] and q.absent_probability == s["absence_probability"],
            "fresh probabilities",
        )
        drift = max(
            drift,
            abs(q.probability - expected["posterior"][j]),
            abs(q.absent_probability - expected["absent"][j]),
        )
        if q.answer is None:
            positions.append(s["position"] is None and reference is None)
            continue
        v = q.answer
        data = {ext: (path / (label + ext)).read_bytes() for ext in (".png", ".html", ".bin")}
        check(
            data[".png"] == v.png() and data[".html"] == v.sheet() and data[".bin"] == v.copy.packet,
            "image or packet changed",
        )
        check(Folio.read(data[".png"]) == v.visual == unpack(data[".html"]), "physical reply")
        check(
            list(q.position) == s["position"] and s["visual"] == v.visual.fingerprint, "key in response"
        )
        for k, b in data.items():
            files[label + k] = digest(b)
        positions.append(
            reference is not None
            and reference["visual"] == v.visual.fingerprint
            and reference["packet"] == data[".bin"].hex()
            and [reference["start"], reference["width"]] == s["position"]
        )
    check(
        files == doc["files"] and set(files) | {"reply.json"} == set(f.name for f in path.iterdir()),
        "files",
    )
    result.update(files=files, match=positions, drift=drift, receipt=sha(path / "reply.json"))
    return result


def main(pin, plan):
    start = book.begin()
    meta = sealed(pin)
    check(sha(PLAN) == plan and not OUT.exists(), "prior")
    check(
        meta["bindings"]["parents"]["fixed"] == live.READERS["fixed"]
        and live.BRIDGE == sha(enrolled.MODEL),
        "release pins",
    )
    pages = list(records(DEST))
    cases = list(records(enrolled.ROWS))
    t = perf_counter()
    reader = live.Reader.bundled()
    restored = perf_counter() - t
    result = []
    details = []
    control = []
    with TemporaryDirectory() as tmp, fitz.open(book.AYTO) as doc, ZipFile(enrolled.IMAGES) as archive:
        for split in book.COHORT:
            roster = book.roster(sha(book.PREPARE), split)
            byid = {row["id"]: row["head"] for page in roster for row in page["entries"]}
            req = next(p for p in cases if p["split"] == split)
            stream = next(r for r in pages if r["split"] == split)
            first = roster[0]
            leaf = first["pdf_page"]
            check(leaf == req["page"] == stream["page"], "original page")
            photo = Path(tmp) / (split + ".png")
            book.render(doc[leaf - 1], first).save(photo)
            t = perf_counter()
            field = reader.page(photo.read_bytes())
            measurement = perf_counter() - t
            originals = defaultdict(list)
            for g in stream["batches"]:
                if g["parent"] != "fixed":
                    continue
                a = originals[g["face"], g["mode"]]
                check(g["start"] == len(a), "order")
                a.extend(g["replies"])
            details.append(dict(split=split, page=first["source"], png=sha(photo), measure=measurement))
            selected = [(f, 0) for f in FACES] + [("mono", len(req["queries"]) // 2)]
            for face, i in selected:
                key = req["queries"][i]
                check(key["positive"] == (i == 0), "polarity")
                raw, support = frames(archive, req["queries"], i, face)
                if face == "ordinary":
                    x = byid[key["id"]]
                    cmd = ["--question", x]
                else:
                    x = Folio.read(raw)
                    picture = Path(tmp) / "key.png"
                    picture.write_bytes(raw)
                    cmd = ["--question-frame", str(picture)]
                if i == 0:
                    for mode in ("raw", "nearest"):
                        proxy = live.Reader(
                            reader.model,
                            keys=reader.keys,
                            layer=reader.layer,
                            mode=mode,
                            palette=reader.palette,
                        )
                        cached = live.Field(proxy, field.tape)
                        _, time = duration(cached, x, [])
                        control.append(dict(split=split, face=face, mode=mode, cache=time))
                for method in ("align", "page"):
                    options = []
                    extras = []
                    if method == "page":
                        frame = Path(tmp) / "support.png"
                        frame.write_bytes(support.framed())
                        extras = [Folio.read(frame.read_bytes())]
                        options = ["--together", "--support-frame", str(frame)]
                    path = Path(tmp) / ("request-" + str(len(result)))
                    row = case(
                        path,
                        split,
                        face,
                        method,
                        photo,
                        field,
                        stream["page_sha"],
                        cmd + options,
                        x,
                        extras,
                        key,
                        originals[face, method][i],
                    )
                    result.append(row)
                    print(
                        split, len(result), face, method, row["match"], round(row["wall"], 3), flush=True
                    )
    check(len(result) == 20 and len(control) == 16 and sha(runfile()) == pin, "requests")
    inventory = [
        "radial/ilm/" + name + ".py"
        for name in (
            "address",
            "calibrated",
            "records",
            "ink",
            "matching",
            "palette",
            "point",
            "paper",
            "language",
        )
    ]
    write(
        OUT,
        dict(
            pin=pin,
            plan=plan,
            program=sha(Path(__file__)),
            runtime={path: sha(Path(path)) for path in inventory},
            pages=details,
            restore=restored,
            peak_child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            exact=sum(all(q["match"]) for q in result),
            drift=max(q["drift"] for q in result),
            requests=result,
            controls=control,
            cost=book.cost(start),
        ),
    )
    print(sha(OUT), read(OUT)["exact"], read(OUT)["cost"])


def runfile():
    return HOME / "freeze.json"


if __name__ == "__main__":
    main(*sys.argv[1:])
