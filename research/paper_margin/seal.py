"""Verify original pixels and paired decisions before exposing any new labels."""

from collections import Counter
import sys
from zipfile import ZipFile
import numpy as np
from research.glyph_measure.seal import canonical
from research.press_test.seal import open_image
from research.reading_refocus.seal import valid
from . import study as s, write
from .study import c, g, base
from .write import w


def inputs(pin):
    out = s.read("write", pin)
    assert out["prior"] == s.PREVIOUS
    data, items = s.sources(out["reservation"])
    assert out["n"] == len(items)
    return out, data, items


def fold(out, items):
    trace = s.rows(out, w.LEDGER)
    i = 0
    for item in items:
        for q in item["questions"]:
            panel = {}
            for form in s.FORMS:
                run = panel[form] = {}
                for name in write.cycle(i):
                    r = next(trace)
                    assert all(
                        r[k] == v for k, v in w.address(item, q, form, name).items()
                    )
                    assert r["files"] == r["hashes"] and r["text"] is None
                    run[name] = r
                i += 1
            yield item, q, panel
    assert next(trace, None) is None and out["calls"] == i * len(s.ALL)


def stamps():
    d = g.read("write", s.PREVIOUS)
    seen = {}
    for q in c.consume(g.W / w.LEDGER, d["files"][w.LEDGER]):
        key = (q["i"], q["question"], q["form"], q["arm"])
        if q["arm"] in s.ALL:
            assert key not in seen
            seen[key] = c.digest(canonical(q))
    assert len(seen) == 2 * g.N * 2 * len(g.FORMS) * 4
    return seen


def shift(rect):
    x, y, r, b = rect
    return [x + s.LEFT, y + s.TOP, r + s.LEFT, b + s.TOP]


def same(a, b):
    done = a["complete"] and b["complete"]
    return dict(
        completed=bool(done),
        same_span=bool(done and a["interval"] == b["interval"]),
        same_tape=bool(done and a["files"] == b["files"]),
        same_address=bool(done and list(map(shift, a["boxes"])) == b["boxes"]),
        same_page=bool(done and list(map(shift, a["source"])) == b["source"]),
        same=bool(
            done
            and a["files"] == b["files"]
            and a["interval"] == b["interval"]
            and list(map(shift, a["boxes"])) == b["boxes"]
        ),
    )


def unedited(a, b, pixels):
    assert all(
        a[k] == b[k] for k in ("status", "interval", "question_boxes", "score", "auto")
    )
    for (x, y, r, h), (u, v, q, z) in zip(a["source"], b["source"], strict=True):
        assert (y, h) == (v, z) and x <= u < q <= r
        assert not pixels[y:h, x:u].any() and not pixels[y:h, q:r].any()


def main(pin):
    t, b = s.begin(
        "seal",
        s.R / "seal.py",
        s.R / "write.py",
        s.path("write"),
        g.R / "seal.py",
        g.old.R / "seal.py",
        base.R / "seal.py",
    )
    out, data, items = inputs(pin)
    previous = stamps()
    status = Counter()
    count = Counter()
    borders = {k: {name: Counter() for name in s.ALL} for k in s.PANELS}
    seen = set()
    with ZipFile(s.asset(out, w.PACK)) as z, s.photos(data) as picture:
        for item, q, panel in fold(out, items):
            for form, methods in panel.items():
                page = open_image(picture(item, form))
                ink = np.asarray(page.convert("L")) < 224
                for name, r in methods.items():
                    if item["i"] < 2 * g.N and name in s.ALL[:4] and form in g.FORMS:
                        assert previous.pop(
                            (item["i"], q["id"], form, name)
                        ) == c.digest(canonical(r))
                        count["repeated"] += 1
                    blobs = {k: base.take(z, v) for k, v in r["hashes"].items()}
                    seen.update(r["hashes"].values())
                    count["marks"] += valid(page, r, blobs)
                    count["completed"] += int(r["complete"])
                    count["calls"] += 1
                    status[name, r["status"]] += 1
                    if form == "grid":
                        assert canonical(r) == canonical(methods["original"])
                if form == "grid":
                    count["grids"] += 1
                for seed in "12":
                    unedited(methods["flow" + seed], methods["crop" + seed], ink)
                    count["identical_proposals"] += 1
            for name in s.ALL:
                borders[item["panel"]][name].update(
                    {
                        k: int(v)
                        for k, v in same(
                            panel["jpeg"][name], panel["border"][name]
                        ).items()
                    }
                )
            if count["calls"] % 1280 == 0:
                print(count["calls"], count["marks"], flush=True)
        assert (
            not previous
            and seen == set(z.namelist())
            and len(seen) == len(z.namelist()) == out["entries"]
        )
    assert count["calls"] == out["calls"] and count["grids"] == 2 * len(items)
    assert status == Counter(
        {(k, a): v for k, row in out["statuses"].items() for a, v in row.items()}
    )
    s.finish(
        "seal",
        t,
        b,
        verified=True,
        write=pin,
        reservation=out["reservation"],
        files=out["files"],
        borders=borders,
        **count,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
