"""Check the source annotations independently of any answer a reader gave."""

from collections import Counter
from zipfile import ZipFile
import sys
import numpy as np
from . import glass, study as g, panels
from .study import c


def selected(renderer):
    style = renderer.page.add_style_tag(
        content="""
    body,#panel,#panel *{color:transparent}
    ::highlight(erase){color:black;background-color:transparent}
    """
    )
    try:
        return renderer.image()
    finally:
        style.evaluate("s=>s.remove()")


def main(sealed):
    t, b = g.begin("shading", g.R / "shading.py", g.R / "glass.py", g.receipt("seal"))
    spec = g.read("seal", sealed)
    data = g.read("panels", spec["panel"])
    plan = g.read("reservation", data["reservation"])
    base = list(c.consume(g.W / "addresses.gz", plan["files"]["addresses.gz"]))
    rows = c.consume(panels.ROOT / "index.gz", data["files"]["index.gz"])
    stats = Counter()
    failures = []
    with ZipFile(
        c.check(panels.ROOT / "photos.zip", data["files"]["photos.zip"])
    ) as files, glass.browser() as (renderer, details):
        assert details == data["renderer"]
        for row in rows:
            i, j = row["i"], row["j"]
            p = base[i]["p"]
            q = base[i]["questions"][j]
            for view in g.VIEWS[1:]:
                rec = row["views"][view]
                image = files.read(rec["source"] + ".png")
                assert image == renderer.open(view, p, q["text"])
                assert c.digest(renderer.erase()) == rec["erased"]
                hidden = renderer.erase((q["left"], q["right"]))
                visible = selected(renderer)
                x, y, z = (np.asarray(glass.read(v)) for v in (image, hidden, visible))
                diff = (x != y).any(2)
                changed = int((diff & (y != 255).any(2)).sum())
                select = (z != 255).any(2)
                mismatch = np.count_nonzero((x[select] != z[select]).any(1))
                missed = int((~select & diff).sum())
                extra = int((select & ~diff).sum())
                shadow = z.astype(np.float64) * y / 255.0
                error = np.abs(shadow - x)
                stats[view + "_views"] += 1
                stats[view + "_failed"] += int(bool(changed or not diff.any()))
                stats[view + "_overlay"] += int(not error.any())
                stats[view + "_identity"] += int(
                    np.array_equal(select, diff) and mismatch == 0 and diff.any()
                )
                stats[view + "_blank"] += int(not select.any())
                if changed or missed or extra or mismatch or not diff.any():
                    record = dict(
                        source=rec["source"],
                        view=view,
                        changed=changed,
                        missed=missed,
                        extra=extra,
                        mismatch=int(mismatch),
                        delta=float(error.max()),
                        area=int(diff.sum()),
                        ink=int(select.sum()),
                    )
                    failures.append(record)
                    if len(failures) < 4:
                        print(record, flush=True)
            if j == 1 and not (i + 1) % 16:
                print(i + 1, stats, flush=True)
    g.publish("shading", t, b, seal=sealed, stats=dict(stats), failures=failures)


if __name__ == "__main__":
    main(*sys.argv[1:])
