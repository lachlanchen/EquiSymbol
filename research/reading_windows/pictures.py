"""Freeze physical whole-page inputs. No answer-bank access."""

import sys
from collections import Counter, defaultdict
from zipfile import ZipFile

from . import study as s
from .reserve import FACES, printing
from .study import c

PAGES = "paper.zip"
INDEX = "questions.gz"
MEDIA = ("clean", "jpeg")


def paths():
    return [
        s.R / "pictures.py",
        s.R / "reserve.py",
        "research/visual_reading/reserve.py",
        "research/answer_transfer/printer.py",
        "equisymbol/window_reader.py",
        s.path("reserve"),
        *FACES,
    ]


def project(plain, out):
    from equisymbol.window_reader import windows

    font = {lang: printing.Print(lang) for lang in s.LANG}
    records = []
    pages = {}
    index = defaultdict(Counter)
    used = set()
    for j, (r, meta) in enumerate(
        zip(s.rows(plain, "sources.gz"), plain["addresses"], strict=True)
    ):
        lang = r["language"]
        p = r["passage"]
        q = r["question"]
        assert meta == dict(
            id=r["id"],
            group=r["group"],
            lang=lang,
            page=c.digest(p),
            question=c.digest(q),
            marks=[len(p), len(q)],
        )
        assert r["id"] not in used and "sites" not in r and "absent" not in r
        used.add(r["id"])
        key = r["group"]
        v = index[lang]
        if key not in pages:
            sheet, locations = font[lang].print(p)
            assert sheet.mode == "L" and len(locations) == len(p)
            images = {}
            for name in MEDIA:
                raw = printing.encode(sheet, name)
                images[name] = c.digest(raw)
                out.writestr(images[name], raw)
            pages[key] = dict(
                page=meta["page"], lang=lang, media=images, size=sheet.size
            )
            v["articles"] += 1
            v["marks"] += len(p)
            v["pixels"] += sheet.width * sheet.height
            v["longest"] = max(v["longest"], len(p))
            v["largest"] = max(v["largest"], sheet.width * sheet.height)
        info = pages[key]
        assert info["page"] == meta["page"] and info["lang"] == lang
        count = len(windows(len(p), len(q)))
        v["questions"] += 1
        v["views"] += count
        v["multiple"] += count > 1
        records.append(
            dict(**r, images=info["media"], size=info["size"], windows=count, index=j)
        )
    assert all(n == 2 for n in Counter(r["group"] for r in records).values())
    assert len(out.namelist()) == len(set(out.namelist())) == 2 * len(pages)
    return records, dict(index)


def main(reserve, calibrate):
    t, b = s.begin("pictures", *paths(), s.path("calibrate"))
    a = s.read("reserve", reserve)
    assert a["qualified"]
    release = s.read("calibrate", calibrate)
    s.file(release, "release.json")
    c.verify(FACES)
    rows = []
    sizes = {}

    def pack(f):
        with ZipFile(f, "w") as z:
            data, counters = project(a, z)
            rows.extend(data)
            sizes.update(counters)

    files = {PAGES: c.install(s.W / PAGES, pack), INDEX: c.rows(s.W / INDEX, rows)}
    print(sizes, flush=True)
    s.finish(
        "pictures",
        t,
        b,
        files=files,
        reserve=reserve,
        calibrate=calibrate,
        quantity=len(rows),
        sizes=sizes,
    )


def sources(pictures, forms=s.VIEWS):
    with ZipFile(s.file(pictures, PAGES)) as archive:
        for j, r in enumerate(s.rows(pictures, INDEX)):
            assert j == r["index"]
            for view in forms:
                item = (
                    r["passage"] if view == "typed" else archive.read(r["images"][view])
                )
                h = c.digest(item)
                if view != "typed":
                    assert h == r["images"][view]
                info = dict(
                    kind="new",
                    language=r["language"],
                    view=view,
                    id=r["id"],
                    family=r["group"],
                    passage=c.digest(r["passage"]),
                    image=h,
                    question=c.digest(r["question"]),
                    marks=len(r["passage"]),
                    prompt=len(r["question"]),
                    nominal=r["windows"],
                    index=j,
                )
                yield info, item, r["question"]


if __name__ == "__main__":
    main(*sys.argv[1:])
