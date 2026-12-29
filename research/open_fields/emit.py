"""Full-volume search on image inputs only. Do not open reference addresses."""

from collections import Counter
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys

import torch

from equisymbol.document_eye import (
    field_station,
    field_directory as d,
    field_accept as select,
)
from . import study as h
from .study import c, base as f


def inference(desk, label, image, method):
    start = perf_counter()
    result = select.answer(desk, image, label["book"], label["task"], method=method)
    elapsed = perf_counter() - start
    record = result.record
    assert record["request"]["rgb"] == label["rgb"]
    assert {k: d.pages.sha(v) for k, v in result.files.items()} == record["sha256"]
    record["elapsed"] = elapsed
    return result


def run(desk, schedule, source, target, rows):
    seen = set()
    assert len(source.namelist()) == len(schedule)
    for n, query in enumerate(schedule):
        assert query["id"] == n and set(query) == {
            "id",
            "book",
            "task",
            "picture",
            "rgb",
        }
        photo = source.read(query["picture"] + ".png")
        assert c.digest(photo) == query["picture"]
        answers = {}
        for k in h.METHOD[n % 3 :] + h.METHOD[: n % 3]:
            reply = inference(desk, query, photo, k)
            answers[k] = reply.record
            for file, data in reply.files.items():
                if file == "original.png":
                    # A full copy of a book page would be redundant. It is
                    # independently regenerated from the identified PDF.
                    assert (
                        d.pages.identity(d.pages.photo(data)) == reply.record["raster"]
                    )
                    continue
                if file == "question.png":
                    assert data == photo
                    continue
                sha = c.digest(data)
                if sha not in seen:
                    target.writestr(ZipInfo(sha), data)
                    seen.add(sha)
        assert len({c.digest(d.rgb_bytes(z["request"])) for z in answers.values()}) == 1
        if answers["unique"]["entry"] is not None:
            a, b = answers["unique"], answers["edit"]
            assert a["sha256"] == b["sha256"] and a["entry"] == b["entry"]
            assert (
                a["match"]["index"] == b["match"]["index"]
                and b["match"]["score"] == 1.0
            )
            assert a["reading"] == a["request"]["reading"] and a["status"] == "ready"
        rows.append(dict(q=query, answers=answers))
        if len(rows) % 96 == 0:
            print("three choices", len(rows), flush=True)
    return len(seen)


def main(pin):
    tick, bind = h.open_stage(
        "responses",
        h.R / "emit.py",
        h.path("sources"),
        f.S / "field_station.py",
        f.S / "field_directory.py",
        f.S / "field_sight.py",
        f.S / "ctc_match.py",
        f.S / "ctc_match.cpp",
        f.S / "field_accept.py",
        f.S / "pages.py",
        f.S / "books.py",
        f.S / "library.py",
        f.path("check"),
        f.path("directory"),
        f.path("fit"),
    )
    torch.set_num_threads(1)
    roster = h.get("sources", pin)
    assert roster["prior"] == h.SOURCE
    work = h.rows(roster, h.QUESTIONS)
    assert len(work) == roster["questions"]
    start = perf_counter()
    app = field_station.Desk.load(h.CHECK)
    assert all(app.choice["entry"].values()) and app.choice["date"]
    loaded = perf_counter() - start
    results, info = [], {}

    def output(fp):
        with ZipFile(h.private(roster, h.PICTURES)) as images, ZipFile(fp, "w") as bank:
            info["images"] = run(app, work, images, bank, results)

    files = {h.PIXELS: c.install(h.W / h.PIXELS, output)}
    assert len(results) == len(work)
    files[h.ANSWERS] = c.rows(h.W / h.ANSWERS, results)
    h.publish(
        "responses",
        tick,
        bind,
        sources=pin,
        check=h.CHECK,
        questions=len(work),
        delivered=3 * len(work),
        files=files,
        loaded=loaded,
        attempts=dict(Counter(k for v in results for k in v["answers"])),
        **info,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
