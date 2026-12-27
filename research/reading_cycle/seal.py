"""Match every caption, answer stroke and intermediate packet before any test join."""

from zipfile import ZipFile
from collections import Counter
from time import perf_counter
import sys
from research.branch_reading.release import cuts
from research.branch_reading.seal import verify
from research.ink_span import read, panels
from research.ink_span.seal import recover
from equisymbol.branches import forms
from radial.stream_folio import png
from . import study as a, release as rel
from .study import c, s, b


def unpack(raw, k):
    return c.consume(a.W / (k + ".gz"), raw["files"][k + ".gz"])


def bind(raw):
    assert set(raw["files"]) == {"interval.gz", "panel.gz", "pictures.zip"}
    for key, h in raw["files"].items():
        c.check(a.W / key, h)
    models = rel.fits(raw["pins"])
    config, meta = rel.partition(models)
    assert config == raw["sources"]
    assert raw["responses"] == rel.count(a.read("roster", config["logic"])["testing"])
    return config, meta


def closure(pin):
    x = a.read("seal", pin)
    raw = a.read("write", x["write"])
    assert x["checked"] == raw["responses"] == sum(x["status"].values())
    assert x["status"] == raw["status"] and not x["joined"]
    bind(raw)
    c.check(a.W / "valid.gz", x["valid"])
    return x, raw


def main(pin):
    t, bound = a.begin(
        "seal",
        a.R / "write.py",
        a.R / "seal.py",
        a.path("write"),
        *rel.code(),
        b.R / "seal.py",
        s.R / "seal.py",
    )
    raw = a.read("write", pin)
    sources, meta = bind(raw)
    qc = Counter()
    status = Counter()
    visited = set()
    cases = Counter()
    checks = []
    stamp = perf_counter()
    with ZipFile(a.W / "pictures.zip") as z, ZipFile(
        c.check(panels.PHOTOS, meta["archive"])
    ) as photos:

        def fetch(key, ext):
            data = z.read(key + ext)
            assert c.digest(data) == key
            visited.add(key + ext)
            return data

        quotes = (
            r for r in read.sequence(panels.sheets(meta)) if r["view"] == "normal"
        )
        for origin, row in zip(quotes, unpack(raw, "interval"), strict=True):
            assert set(row["arms"]) == set(a.ARMS)
            assert all(row[k] == origin[k] for k in origin)
            photo = panels.photo(photos, row["source"])
            for name, r in row["arms"].items():
                n = recover(photo, r, z)
                if n:
                    visited.update(r[key] + "." + key for key in ("png", "eqg"))
                qc["quote/" + name + ("/complete" if n else "/lost")] += 1
                status["quote/" + name + "/" + r["status"]] += 1
        print("quotes", sum(qc.values()), round(perf_counter() - stamp, 2), flush=True)
        items = zip(rel.panels(sources), unpack(raw, "panel"), strict=True)
        for j, ((section, key, face), row) in enumerate(items):
            assert row["id"] == key["id"] and row["doc"] == key["doc"]
            assert row["face"] == face and row["section"] == section
            cases[section] += 1
            variants = rel.requested(section)
            images = {}
            for kind in ["normal", "reverse"] if section == "test" else ["normal"]:
                page, bands = forms.print_page(cuts(kind, key["fields"]), face)
                assert png(page) == fetch(row["pages"][kind], ".png")
                images[kind] = page, bands
            valid = {}
            for name in a.ARMS:
                for view in variants:
                    tag = name + "_" + view
                    out = row["arms"][tag]
                    page, bands = images["reverse" if view == "reverse" else "normal"]
                    ok = verify(out, page, bands, fetch, "full")
                    valid[tag] = ok
                    qc[section + "/" + tag + ("/complete" if ok else "/lost")] += 1
                    status[section + "/" + name + "/" + view + "/" + out["stop"]] += 1
            assert set(valid) == set(row["arms"]) and set(images) == set(row["pages"])
            checks.append(dict(id=key["id"], face=face, section=section, valid=valid))
            if (j + 1) % 250 == 0:
                print("forms", j + 1, round(perf_counter() - stamp, 2), flush=True)
        assert len(visited) == len(z.namelist()) and set(z.namelist()) == visited
    assert raw["status"] == status and sum(qc.values()) == raw["responses"]
    assert cases == raw["forms"]
    a.emit(
        "seal",
        t,
        bound,
        write=pin,
        checked=sum(qc.values()),
        status=status,
        checks=qc,
        archive=len(visited),
        joined=False,
        valid=c.rows(a.W / "valid.gz", checks),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
