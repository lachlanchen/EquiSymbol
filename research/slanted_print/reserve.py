"""Matched image-only requests. No proposed answers or label joins."""

from io import BytesIO
from zipfile import ZipFile, ZipInfo, ZIP_STORED
from pathlib import Path
import sys
from PIL import Image

from research.open_reading import reserve as r
from research.receipt_transfer import study as scans
from . import study as s
from .study import old, c

IMAGES = "slants.zip"
ANGLES = (1.5, -1.5, 3, -3, 5, -5, 7.5, -7.5)
TILT = "tilt:20270102:"


def selected(cases):
    for name in s.ORIGINS:
        subset = [x for x in cases if x["lang"] == name]
        order = sorted(subset, key=lambda row: c.digest(TILT + row["pid"]))
        used = set()
        for row in order:
            if row["group"] in used:
                continue
            assert len(row["questions"]) == 2
            i = len(used)
            yield row, [ANGLES[(i + j) % 8] for j in (0, 2, 5)]
            used.add(row["group"])
            if len(used) == 48:
                break
        if len(used) < 40:
            raise ValueError("Not enough titles")


def turned(raw, angle):
    with Image.open(BytesIO(raw)) as im:
        assert im.mode == "L" and im.format == "PNG"
        result = im.rotate(angle, Image.Resampling.BICUBIC, expand=True, fillcolor=255)
    return result


def labels(x):
    return (x["page_png"], *(row["png"] for row in x["questions"]))


def addresses(panel):
    images = old.file(panel, r.PAGES)
    with ZipFile(images) as archive:
        for x, angles in selected(panel["cases"]):
            parts = []
            for before, a in zip(labels(x), angles, strict=True):
                raw = archive.read(before + ".png")
                assert c.digest(raw) == before
                view = turned(raw, a)
                buf = BytesIO()
                view.save(buf, format="PNG")
                generated = buf.getvalue()
                parts.append(
                    (
                        dict(
                            original=before,
                            angle=a,
                            sha=c.digest(generated),
                            width=view.width,
                            height=view.height,
                        ),
                        generated,
                    )
                )
            yield (
                dict(
                    group=x["group"],
                    lang=x["lang"],
                    pid=x["pid"],
                    inputs=[q[0] for q in parts],
                ),
                parts,
            )


def publish(fp, panel, rows):
    complete = set()
    with ZipFile(fp, "w", compression=ZIP_STORED) as out:
        for x, parts in addresses(panel):
            for record, photo in parts:
                sha = record["sha"]
                if sha not in complete:
                    out.writestr(ZipInfo(sha + ".png"), photo)
                    complete.add(sha)
            rows.append(x)


def vendors():
    seen = set()
    for x, data, _ in scans.stream(s.RECEIPTS, "report"):
        if x["vendor"] in seen:
            continue
        seen.add(x["vendor"])
        im = scans.photo(data)
        assert scans.rgb(im) == x["picture"] and c.digest(data) == x["source"]
        yield (
            dict(
                ordinal=x["ordinal"],
                vendor=x["vendor"],
                source=x["source"],
                picture=x["picture"],
                w=im.width,
                h=im.height,
            ),
            im,
        )
    assert len(seen) == 51


def main(pin):
    t, b = s.begin(
        "reservation",
        s.R / "reserve.py",
        old.R / "reserve.py",
        scans.R / "study.py",
        Path("research/paired_fields/download.py"),
        c.check(old.path("reservation"), s.PAGES),
        c.check(scans.path("reserve"), s.RECEIPTS),
        c.check(scans.path("seal"), s.SEALED),
        c.check(scans.path("result"), s.CONFIRM),
    )
    assert pin == s.PLAN
    pop = old.read("reservation", s.PAGES)
    examples = []
    files = {
        IMAGES: c.install(s.W / IMAGES, lambda stream: publish(stream, pop, examples))
    }
    shops = [x for x, _ in vendors()]
    assert len(shops) == 51 and len(set(v["pid"] for v in examples)) == len(examples)
    # Oversize vendor pages go to the common camera, which records a refusal.
    over = sum(x["w"] * x["h"] > 16_000_000 for x in shops)
    assert max(x["w"] * x["h"] for x in shops) <= 64_000_000
    assert (
        c.digest(s.code.base().encode())
        == old.read("export", s.EXPORTED)["files"]["read-engine.js"]
    )
    s.finish(
        "reservation",
        t,
        b,
        files=files,
        cases=examples,
        vendors=shops,
        angles=ANGLES,
        seed=s.SEED,
        parent=s.PAGES,
        previous=s.OLD_OUTPUT,
        original_folds=s.RECEIPTS,
        camera=c.digest(s.code.js()),
        bytes_added=len(s.code.js()) - len(s.code.base().encode()),
        articles={k: sum(x["lang"] == k for x in examples) for k in s.ORIGINS},
        upright=len(pop["cases"]),
        source_pages=len(examples),
        publisher_scans=len(shops),
        over_camera_limit=over,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
