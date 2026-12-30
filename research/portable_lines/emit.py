"""Replay stored PNGs through the ordinary offline controls. No answer store here."""

from time import perf_counter
from zipfile import ZipFile, ZIP_STORED
import sys

from . import driver, study as s
from .study import c

REPLIES = "submissions.jsonl.gz"
ARCHIVE = "returns.zip"


def store(z, seen, outputs):
    names = {}
    for key, part in outputs.items():
        h = c.digest(part)
        names[key] = h
        if h not in seen:
            z.writestr(h, part)
            seen.add(h)
    return names


def run(pin):
    t = s.open_stage()
    release = s.verified("release", pin)
    assert release["verified"]
    package = release["package"]["sha256"]
    file = c.check(s.HTML, package)
    plan = s.screens()
    view = c.read(s.PREV / "render.json", s.SCREEN)
    paths = [s.A / "release.json", s.PREV / "render.json", s.PREV / "source.json"]
    bounds = c.pins(paths) | s.sources()
    assert view["source"] == bounds[str(s.PREV / "source.json")]
    items = []
    seen = set()
    with ZipFile(s.MEDIA / "screens.zip") as media, ZipFile(
        s.W / ARCHIVE, "x", compression=ZIP_STORED
    ) as output:

        def field(h):
            raw = media.read(h)
            assert c.digest(raw) == h
            return ("image", raw)

        with driver.open_file(file, dict(width=1248, height=820)) as (page, info):
            start = perf_counter()
            for i, r in enumerate(plan, 1):
                rec, files = driver.operate(
                    page, field(r["page"]), field(r["question"])
                )
                items.append(
                    dict(request=r, answer=rec, files=store(output, seen, files))
                )
                if i % 24 == 0:
                    print(
                        i, "requests", round(perf_counter() - start, 3), "s", flush=True
                    )
            total = perf_counter() - start
    assert len(items) == 768 and c.sha(file) == package and plan == s.screens()
    files = {ARCHIVE: c.sha(s.W / ARCHIVE), REPLIES: c.rows(s.W / REPLIES, items)}
    s.release(
        "browser",
        t,
        bounds,
        release=pin,
        package=package,
        requests=len(items),
        files=files,
        process=info,
        wall_s=total,
        distinct=len(seen),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
