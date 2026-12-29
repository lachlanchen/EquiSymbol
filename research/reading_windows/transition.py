"""After scoring, count what moves when only the form of the page changes."""

from collections import Counter, defaultdict
from math import isclose
import sys

from . import study as s


def classify(r):
    if r["failure"]:
        return "failure"
    assert r["offered"] != r["declined"]
    outcome = (
        ("both" if r["exact"] else "location")
        if r["location"]
        else ("spelling" if r["exact"] else "neither")
    )
    return outcome + ("_returned" if r["offered"] else "_declined")


def table(rows, methods, view, arm):
    yes = Counter()
    no = Counter()
    totals = Counter()
    for d in rows.values():
        assert set(d) == set(s.VIEWS)
        a, b = d["typed"], d[view]
        assert (a["id"], a["group"], a["absent"]) == (b["id"], b["group"], b["absent"])
        f, g = a["readings"][arm], b["readings"][arm]
        if not a["absent"]:
            yes[(classify(f), classify(g))] += 1
        else:
            assert not (f["location"] or g["location"] or f["exact"] or g["exact"])
            no[(classify(f), classify(g))] += 1
        totals.update(
            dict(
                proposed=int(g["exact"]),
                offered=int(g["offered"]),
                located=int(g["location"] and g["offered"]),
                right=int(g["exact"] and g["offered"]),
                refused=int(g["declined"] and a["absent"]),
                seconds=g["seconds"],
            )
        )
    n = methods["n"]
    assert sum(yes.values()) == sum(no.values()) == n
    v = methods["methods"][arm]["totals"]
    for k, j in zip(
        ["proposed", "offered", "located", "right", "refused", "seconds"],
        ["proposals", "offered", "located", "right", "declined", "seconds"],
        strict=True,
    ):
        assert isclose(totals[k], v[j], rel_tol=1e-13)

    def count(z):
        return [{"typed": k[0], "image": k[1], "n": v} for k, v in sorted(z.items())]

    def proper(x):
        return x in ("both_returned", "spelling_returned")

    out = Counter()
    for (a, b), c in yes.items():
        if proper(a):
            if proper(b):
                k = "both"
            elif b == "location_returned":
                k = "located_only"
            elif b.endswith("_declined"):
                k = "withheld"
            else:
                k = "returned_wrong"
        elif proper(b):
            k = "image_only"
        else:
            k = "neither"
        out[k] += c
    return dict(present=count(yes), absent=count(no), hits=out)


def main(pin):
    start, bindings = s.begin(
        "transition", s.path("result"), s.path("check"), s.R / "transition.py"
    )
    check = s.read("check", pin)
    assert check["verified"]
    result = s.read("result", check["result"])
    rows = {lang: defaultdict(dict) for lang in s.LANG}
    for r in s.rows(result, "new-grades.gz"):
        group = rows[r["language"]][r["id"]]
        assert r["view"] not in group
        group[r["view"]] = r
    tables = {
        k: {
            v: {
                name: table(records, result["studies"][k][v], v, name)
                for name in ("frozen", "local", "joint")
            }
            for v in ("clean", "jpeg")
        }
        for k, records in rows.items()
    }
    s.finish("transition", start, bindings, check=pin, tables=tables)


if __name__ == "__main__":
    main(*sys.argv[1:])
