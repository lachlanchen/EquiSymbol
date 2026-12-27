"""Capture two questions and their erasures without opening reference positions."""

from zipfile import ZipFile, ZipInfo
import sys
from . import glass, study as g
from .study import s, c

ROOT = g.W / "panels"


def registered(pin):
    data = g.read("reservation", pin)
    assert data["eligible"] and data["counts"]["selected"] >= 32
    for i, r in enumerate(c.consume(g.W / "pages.gz", data["files"]["pages.gz"])):
        ref = data["cases"][i]
        assert (
            r["i"] == i
            and c.digest(r["passage"]) == ref["passage"]
            and [c.digest(q) for q in r["questions"]] == ref["questions"]
        )
        yield r


def write(z, indices, raw):
    key = c.digest(raw)
    if key not in indices:
        z.writestr(ZipInfo(key + ".png"), raw)
        indices.add(key)
    return key


def main(pin):
    t, b = g.begin(
        "panels",
        g.R / "glass.py",
        g.R / "panels.py",
        s.R / "sheets.py",
        "research/twin_print/draw.py",
        g.receipt("reservation"),
    )
    pages = list(registered(pin))
    manifest = []
    files = {}
    with glass.browser() as (renderer, config):

        def collect(stream):
            keys = set()
            with ZipFile(stream, "w") as z:
                for row in pages:
                    i, p = row["i"], row["passage"]
                    for j, q in enumerate(row["questions"]):
                        case = dict(i=i, j=j, views={})
                        for view in g.VIEWS:
                            if view == "reference":
                                actual = glass.physical(p, q)
                                erased = None
                            else:
                                actual = renderer.open(view, p, q)
                                blank = renderer.erase()
                                glass.hide(actual, blank)
                                erased = write(z, keys, blank)
                            case["views"][view] = dict(
                                source=write(z, keys, actual),
                                erased=erased,
                                size=list(glass.read(actual).size),
                            )
                        manifest.append(case)
                    if (i + 1) % 8 == 0:
                        print("documents", i + 1, "files", len(keys), flush=True)

        files["photos.zip"] = c.install(ROOT / "photos.zip", collect)
        files["index.gz"] = c.rows(ROOT / "index.gz", manifest)
    assert len(manifest) == 2 * len(pages)
    count = 0
    with ZipFile(c.check(ROOT / "photos.zip", files["photos.zip"])) as z:
        names = set()
        for rec in c.consume(ROOT / "index.gz", files["index.gz"]):
            for k, v in rec["views"].items():
                for mode in ["source", "erased"]:
                    key = v[mode]
                    if key is None:
                        assert k == "reference" and mode == "erased"
                        continue
                    names.add(key + ".png")
                    count += 1
                    x = z.read(key + ".png")
                    assert c.digest(x) == key and list(glass.read(x).size) == v["size"]
        assert (
            set(z.namelist()) == names
            and len(names) == len(z.namelist())
            and count == len(pages) * 10
        )
    g.publish(
        "panels",
        t,
        b,
        reservation=pin,
        renderer=config,
        files=files,
        documents=len(pages),
        questions=len(manifest),
        distinct=len(names),
        images=count,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
