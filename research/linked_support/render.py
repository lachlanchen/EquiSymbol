"""Use the identical browser, fonts and settings as the first panel."""

from time import perf_counter
from zipfile import ZipFile, ZIP_STORED
from playwright.sync_api import sync_playwright
import sys
from research.stream_camera.render import (
    FACES,
    VIEWS,
    open_face,
    capture,
    MEDIA,
    ADDRESSES,
    GEOMETRY,
)
from . import study as s, source as select
from .study import c


def main(pin):
    t, b = s.begin(
        "render",
        c.check(s.path("source"), pin),
        s.R / "render.py",
        "research/stream_camera/render.py",
        s.R / "source.py",
        "research/stream_camera/render.py",
        *[c.check(path, digest) for *_, path, digest in FACES.values()],
    )
    src = s.read("source", pin)
    roster = list(s.rows(src, select.SOURCES))
    assert len(roster) == src["pages"]
    start = perf_counter()
    rows = []
    positions = []
    digest = set()
    labels = {k: dict(ok=0, unavailable=0, pixels=0) for k in VIEWS}
    with sync_playwright() as tool, ZipFile(
        s.W / MEDIA, "x", compression=ZIP_STORED
    ) as archive:
        browser = tool.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            version = browser.version
            for kind in VIEWS:
                page = open_face(browser, kind)
                stats = labels[kind]
                for j, r in enumerate(roster):
                    if kind != "phone" and r["corpus"] == "squad":
                        continue
                    pictures = []
                    lattice = []
                    for v in [r["passage"], *r["questions"]]:
                        data, frame, error = capture(page, v)
                        lattice.append(frame)
                        if error is not None:
                            stats["unavailable"] += 1
                            pictures.append(dict(error=error, sha=None))
                            continue
                        stats["ok"] += 1
                        addr = c.digest(data)
                        size = [frame["width"], frame["height"]]
                        stats["pixels"] += size[0] * size[1]
                        pictures.append(dict(sha=addr, error=None, size=size))
                        if addr not in digest:
                            archive.writestr(addr, data)
                            digest.add(addr)
                    common = dict(id=r["id"], view=kind, index=j)
                    rows.append(dict(**common, images=pictures))
                    positions.append(dict(**common, items=lattice))
                    if j % 32 == 31:
                        print(
                            kind,
                            j + 1,
                            stats["unavailable"],
                            round(perf_counter() - start, 1),
                            flush=True,
                        )
                page.close()
        finally:
            browser.close()
    assert len(rows) == len(roster) + 192
    files = {
        MEDIA: c.sha(s.W / MEDIA),
        ADDRESSES: c.rows(s.W / ADDRESSES, rows),
        GEOMETRY: c.rows(s.W / GEOMETRY, positions),
    }
    assert (s.W / MEDIA).stat().st_size < 600 << 20
    s.finish(
        "render",
        t,
        b,
        source=pin,
        files=files,
        browser=version,
        distinct=len(digest),
        totals=labels,
        verified=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
