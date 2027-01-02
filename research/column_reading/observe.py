"""Read all originals and both views identically for both language models."""

import sys
from collections import Counter
from time import perf_counter
from zipfile import ZipFile, ZipInfo
from equisymbol.coherent_reading import installation
from equisymbol.coherent_reading.reader import Reader
from equisymbol.column_reading import scan
from equisymbol.paired_stream import PairedStrip
from research.answer_runs import camera
from . import project, study as s
from .study import c

PHOTOS = "readings.zip"
RECORDS = "observations.jsonl.gz"
Q = "questions.jsonl.gz"
ORDERINGS = ("lines", "columns")
CODE = [
    *project.CODE,
    s.E / "__init__.py",
    s.E / "partition.py",
    s.E / "scan.py",
    s.R / "observe.py",
    s.question.R / "camera.py",
]


def modes():
    return (
        "original_lines",
        "original_columns",
        "exchanged_lines",
        "exchanged_columns",
        "typed",
    )


def normalize(d, text):
    return d.read(text)


def retained(log):
    # Match the fifteen strata in the application. No key or label required.
    stats = Counter()
    rows = []
    for k, (key, p, question) in enumerate(camera.cases()):
        name = "-".join(
            str(key[x]) for x in ("part", "lang", "source", "donor") if x in key
        )
        if stats[name] >= 4:
            continue
        stats[name] += 1
        assert p is not None and c.digest(p) == key["p"]
        image = camera.control.open_ink(p)
        plan = scan.inspect(scan.camera_image(image))
        rows.append(dict(index=k, stratum=name, sha=key["p"], blocks=len(plan.regions)))
    assert len(stats) == 15 and sum(stats.values()) == 60
    return dict(count=len(rows), single=sum(p["blocks"] == 1 for p in rows), cases=rows)


def run(eye, source, book, questions, stats, archive):
    keys = set()

    def put(x):
        sha = c.digest(x.eqr)
        if sha not in keys:
            archive.writestr(ZipInfo(sha + ".eqr"), x.eqr)
            keys.add(sha)
        return dict(
            sha=sha,
            text=x.text,
            cells=x.record["count"],
            anonymous=x.record["anonymous"],
        )

    for i, p in enumerate(s.rows(source, project.BOOK)):
        for q in p["questions"]:
            if q not in questions:
                questions[q] = put(normalize(eye, q))
        x = {k: p[k] for k in ("id", "lang", "family")}
        x["q"] = [questions[k]["sha"] for k in p["questions"]]
        x["views"] = {}
        for mode in modes():
            tick = perf_counter()
            stat = dict(error=None)
            try:
                if mode == "typed":
                    current = normalize(eye, p["typed"])
                    stat["source"] = c.digest(p["typed"])
                    stat["cuts"] = None
                else:
                    view, way = mode.split("_")
                    frame = project.image(p[view])
                    stat["source"] = p[view]
                    v = scan.scan(eye, frame, way == "columns")
                    current = v.reading
                    assert len(v.cuts) == current.record["count"]
                    stat.update(cuts=v.cuts, layout=v.layout)
                    stats[mode + "_arranged"] += int(v.layout["ordered"])
                    stats["located"] += sum(z is not None for z in v.cuts)
            except ValueError as exc:
                if (
                    "changed" in str(exc)
                    or "outside" in str(exc)
                    or "strokes" in str(exc)
                ):
                    raise
                stat["error"] = str(exc)[:140]
                stats[mode + "_fail"] += 1
            else:
                stat.update(put(current))
                assert len(PairedStrip.loads(current.eqr)) == stat["cells"]
                stats[mode + "_read"] += 1
            stat["seconds"] = perf_counter() - tick
            x["views"][mode] = stat
        for view in project.VIEWS:
            a = x["views"][view + "_lines"]
            b = x["views"][view + "_columns"]
            if not b["error"] and not b["layout"]["ordered"]:
                assert a["sha"] == b["sha"] and a["cuts"] == b["cuts"]
        book.append(x)
        print(
            i, p["id"], sum(bool(z["error"]) for z in x["views"].values()), flush=True
        )
    return len(keys)


def main(pin, seal):
    assert seal == s.APP == installation.BROWSER
    raw = s.question.read(
        "camera", "85d01b749e8b9f3eae1a1cd06e6955c2f4dd17e68044c6196300b686edca7cb3"
    )
    t, b = s.begin(
        "observations",
        *CODE,
        *raw["bindings"],
        c.check(s.path("projection"), pin),
        c.check(
            s.question.path("camera"),
            "85d01b749e8b9f3eae1a1cd06e6955c2f4dd17e68044c6196300b686edca7cb3",
        ),
    )
    root = s.read("projection", pin)
    checks = retained(raw)
    print("retention", checks["single"], checks["count"], flush=True)
    book = []
    questions = {}
    stats = Counter()
    sizes = []
    with Reader() as eye:
        assert raw["patch"] == eye.patch
        tick = perf_counter()

        def save(fp):
            with ZipFile(fp, "w") as z:
                sizes.append(run(eye, root, book, questions, stats, z))

        files = {PHOTOS: c.install(s.W / PHOTOS, save)}
        runtime = perf_counter() - tick
    assert len(book) == root["count"] and len(questions) == 10
    files[RECORDS] = c.rows(s.W / RECORDS, book)
    files[Q] = c.rows(s.W / Q, questions.values())
    print(stats, flush=True)
    s.finish(
        "observations",
        t,
        b,
        projection=pin,
        reader=seal,
        patch=raw["patch"],
        files=files,
        retention=checks,
        counts=dict(stats),
        unique=sizes[0],
        read_s=runtime,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
