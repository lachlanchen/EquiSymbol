"""Verify original photographed answer pixels through the installed local client."""

from collections import Counter
from io import BytesIO
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from PIL import Image, ImageOps
from radial.stream_folio import Glyph

import ilm_client
from equisymbol.document_eye import crop
from research.reading_paper.browser import server
from research.visible_cut.browser import verify

from . import study as s
from .study import c

PLAN = "003155e41aaf26f96a0ccf92c284868cc3433b7580d87c65f4ceade88a67f5aa"
SOURCE = "fa10fd83e2d2db4fa42005407f9849a18d7c46ad54050cb1ed1ab8a9066eda39"
LOG = "7140e508f38c672304bd80456815ad0ecc9c1101f5ab784a65652c6354abb52a"
APP = Path("equisymbol/document_eye")
RECORD = "client.gz"
STAGE = "client"


def send(api, photo, question, ref):
    assert c.digest(photo) == ref["media"] and ref["arm"] == "crop1" and ref["complete"]
    header = dict(
        i=ref["i"], question=ref["question"], form=ref["form"], media=ref["media"]
    )
    start = perf_counter()
    try:
        reply = api.ask(question, photo, mode="highlight")
    except ilm_client.ReadingError as exc:
        return dict(
            header, seconds=perf_counter() - start, error=type(exc).__name__, matches={}
        )
    duration = perf_counter() - start
    r = reply.record
    assert (
        r["model"]["camera"] == "crop1" and r["model"]["camera_sha256"] == crop.WEIGHTS
    )
    actual = verify(reply)
    # Replay without using the model's source image or transformation helpers.
    with Image.open(BytesIO(photo)) as raw:
        view = ImageOps.exif_transpose(raw)
        assert (
            tuple(Glyph.from_image(view.crop(tuple(b))) for b in r["boxes"])
            == actual["answer"]
        )
    answer = {k: c.digest(reply.files[k]) for k in ("answer.eqg", "answer.png")}
    matches = dict(
        interval=r["location"]["answer"] == ref["interval"],
        source=r["fields"]["source"]["boxes"] == ref["source"],
        question=r["fields"]["question"]["boxes"] == ref["question_boxes"],
        files=answer == ref["hashes"],
    )
    return dict(
        header,
        seconds=duration,
        error=None,
        matches=matches,
        hashes=answer,
        model=r["model"]["camera_sha256"],
        interval=r["location"]["answer"],
        boxes=r["boxes"],
        spelling=reply.text is not None,
    )


def summary(rows):
    counts = Counter(k for x in rows for k, v in x["matches"].items() if v)
    return dict(
        n=len(rows),
        failed=sum(x["error"] is not None for x in rows),
        verified=sum(x["error"] is None for x in rows),
        matches=dict(counts),
        all_equal=sum(bool(x["matches"]) and all(x["matches"].values()) for x in rows),
        median_seconds=median(x["seconds"] for x in rows),
    )


def main(pid):
    t, b = s.begin(
        STAGE,
        s.R / "browser.py",
        c.check(s.A / "application.md", PLAN),
        APP / "room.py",
        APP / "room.js",
        APP / "highlight.py",
        APP / "crop.py",
        APP / "placed.py",
        s.PROGRAM,
        Path("ilm_client.py"),
        Path("research/reading_paper/browser.py"),
        Path("research/visible_cut/browser.py"),
        s.path("check"),
        s.path("write"),
        s.path("reservation"),
    )
    assert s.read("check", crop.PROOF)["eligible"] == "crop1"
    d = s.read("write", LOG)
    assert d["reservation"] == SOURCE
    data, source = s.sources(SOURCE)
    assert len(source) == 288
    ref = {
        (r["i"], r["question"], r["form"]): r
        for r in s.rows(d, "responses.gz")
        if r["panel"] == "next" and r["arm"] == "crop1"
    }
    assert len(ref) == 960
    before = server(pid, True)
    api = ilm_client.Reader()
    assert api.capabilities()["camera"] == "crop1"
    results = []
    with s.photos(data) as photo:
        for item in source[-96:]:
            for q in item["questions"]:
                for form in s.FORMS:
                    old = ref.pop((item["i"], q["id"], form))
                    results.append(send(api, photo(item, form), q["q"], old))
            if len(results) % 80 == 0:
                print(len(results), summary(results), flush=True)
    assert not ref
    groups = {k: summary([x for x in results if x["form"] == k]) for k in s.FORMS}
    total = summary(results)
    h = c.rows(s.W / RECORD, results)
    assert summary(list(c.consume(s.W / RECORD, h))) == total
    s.finish(
        STAGE,
        t,
        b,
        proof=crop.PROOF,
        total=total,
        by_form=groups,
        files={RECORD: h},
        before=before,
        after=server(pid, True),
        request="highlight",
        original_pixels=total["verified"] == 960,
    )
    print(total)


if __name__ == "__main__":
    main(*sys.argv[1:])
