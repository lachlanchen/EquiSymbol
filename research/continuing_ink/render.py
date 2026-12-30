"""Private unmarked browser screenshots and a fixed unrelated story control."""

from collections import Counter
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from playwright.sync_api import sync_playwright
from research.stream_camera import render as camera
from . import reserve, study as s
from .study import c

PIXELS = "paper/screens.zip"
INDEX = "paper/screens.jsonl.gz"
COPY = "paper/layout.jsonl.gz"


def donors(rows):
    for i, r in enumerate(rows):
        assert r["ordinal"] == i
        for ahead in range(1, len(rows)):
            j = (i + ahead) % len(rows)
            if rows[j]["group"] == r["group"] and rows[j]["title"] != r["title"]:
                yield j
                break
        else:
            raise ValueError("No different story")


def main(pin):
    face = camera.FACES["page"]
    start = s.start(
        "screens",
        s.path("source"),
        s.R / "render.py",
        s.R / "reserve.py",
        "research/stream_camera/render.py",
        c.check(*face[-2:]),
    )
    data = s.read("source", pin)
    stats = Counter()
    key = set()
    layout = []
    ledger = []
    rows = list(s.records(data, reserve.INPUT))
    assert data["inputs"] == len(rows)
    with TemporaryDirectory(dir=s.W) as tmp:
        work = Path(tmp)
        (work / "paper").mkdir()
        with sync_playwright() as tool, ZipFile(
            work / PIXELS, "x", compression=ZIP_STORED
        ) as archive:
            browser = tool.chromium.launch(headless=True)
            try:
                version = browser.version
                page = camera.open_face(browser, "page")
                prior = {}
                for i, (r, d) in enumerate(zip(rows, donors(rows), strict=True)):
                    entry = dict(id=r["id"], ordinal=i, donor=d)
                    for name in ("passage", "question"):
                        body = r[name]
                        if body not in prior:
                            image, frame, err = camera.capture(page, body)
                            digest = None
                            if err is None:
                                digest = c.digest(image)
                                if digest not in key:
                                    archive.writestr(digest, image)
                                    layout.append(dict(png=digest, frame=frame))
                                    key.add(digest)
                            prior[body] = dict(png=digest, error=err)
                            stats["browser_calls"] += 1
                        entry[name] = prior[body]
                        stats[
                            name
                            + ("_ok" if entry[name]["png"] is not None else "_error")
                        ] += 1
                    ledger.append(entry)
                    if i % 200 == 199:
                        print(i + 1, len(key), flush=True)
            finally:
                browser.close()
        c.rows(work / INDEX, ledger)
        c.rows(work / COPY, layout)
        assert len(layout) == len(key)
        assert not (s.W / "paper").exists()
        (work / "paper").rename(s.W / "paper")
    files = {k: c.sha(s.W / k) for k in (PIXELS, INDEX, COPY)}
    print(stats, len(key), flush=True)
    s.finish(
        "screens",
        start,
        source=pin,
        files=files,
        version=version,
        unique=len(key),
        rows=len(ledger),
        settings=face,
        stats=stats,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
