"""One collection through the actual public browser core before scoring."""

import base64
from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo

from research.open_reading import driver as base, reserve as r
from . import study as s, sources, driver, actions
from .study import c, old

LOG = "proposals.jsonl.gz"
INK = "cuts.zip"


def cases(panel):
    rows = list(s.rows(panel, sources.INPUTS))
    assert rows == panel["cases"]
    original = old.read("reservation", s.PAGES)
    retention = []
    for x in original["cases"]:
        pair = sources.rank("retention", x["pid"])
        for i, q in enumerate(x["questions"]):
            retention.append(
                dict(
                    source="retained_" + x["lang"],
                    lang=x["lang"],
                    group=x["group"],
                    uid=sources.rank("retention", x["pid"], i),
                    pair=pair,
                    p=x["page_png"],
                    q=q["png"],
                )
            )
    assert (
        len(retention) == 512
        and len(set(x["uid"] for x in rows + retention)) == len(rows) + 512
    )
    return rows + retention


def material(panel):
    return dict(
        fresh=s.file(panel, sources.PAGES),
        previous=old.file(old.read("reservation", s.PAGES), r.PAGES),
    )


def inputs(group, case):
    def get(key):
        raw = group.read(key + ".png")
        assert c.digest(raw) == key
        return base.picture(raw)

    return dict(
        page=get(case["p"]),
        query=get(case["q"]),
        pageId="i" + case["p"],
        queryId="i" + case["q"],
    )


def read(cases, archive, ask, cut, output, seen, summary):
    now = perf_counter()
    with ZipFile(archive["fresh"]) as x, ZipFile(archive["previous"]) as y:
        for j, case in enumerate(cases):
            z = y if case["source"].startswith("retained_") else x
            record = ask(inputs(z, case))
            raw = record.pop("eqr", None)
            if raw:
                blob = base64.b64decode(raw, validate=True)
                key = c.digest(blob)
                record["packet"] = key
                if key not in seen:
                    output.writestr(ZipInfo(key + ".eqr"), blob)
                    seen.add(key)
            assert bool(raw) == (record["status"] == "chosen")
            summary[record["status"]] += 1
            yield dict(case=case, decision=actions.actions(record, cut), **record)
            if (j + 1) % 20 == 0:
                print(
                    "read",
                    case["source"],
                    j + 1,
                    len(cases),
                    round(perf_counter() - now, 2),
                    flush=True,
                )


def main(pin):
    t, b = s.begin(
        "outputs",
        s.R / "emit.py",
        s.R / "actions.py",
        s.R / "sources.py",
        old.R / "reserve.py",
        *base.SOURCES,
        *driver.SOURCES,
        c.check(s.path("calibration"), pin),
    )
    settings = s.read("calibration", pin)
    exported = s.read("export", settings["export"])
    panel = s.read("reservation", settings["reservation"])
    assert exported["reservation"] == settings["reservation"]
    roster = cases(panel)
    archive = material(panel)
    stats = Counter()
    seen = set()
    with driver.session(exported["files"], exported["model"]) as (ready, ask), ZipFile(
        s.W / INK, "x"
    ) as z:
        results = read(roster, archive, ask, settings["cut"], z, seen, stats)
        files = {LOG: c.rows(s.W / LOG, results)}
    files[INK] = c.sha(s.W / INK)
    assert stats.total() == len(roster) and material(panel) == archive
    s.finish(
        "outputs",
        t,
        b,
        calibration=pin,
        reservation=settings["reservation"],
        export=settings["export"],
        runtime=ready,
        files=files,
        cases=len(roster),
        states=dict(stats),
        packets=len(seen),
        cut=settings["cut"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
