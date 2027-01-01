"""Close every photographed and typed condition before opening any answers."""

import base64
from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo

from research.open_reading import driver as origin, emit as e, reserve as ro
from . import study as s, driver
from .study import c, old

LOG = e.LOG
INK = e.INK
OLD = ("original", "alias", "typed", "typed_alias")
NEW = ("optics", "joint")
FRESH = OLD + NEW
LANGS = ("tc", "en", "zh")
COMPANION = "exchange"


def arrangements(pin):
    panel = s.read("reservation", pin)
    pages = list(s.rows(panel, ro.PANEL))
    assert len(pages) == len(panel["cases"]) == panel["counts"]["retained"]
    for row, address in zip(pages, panel["cases"], strict=True):
        assert row["lang"] == address["lang"] == "zh"
        assert all(row[k] == address[k] for k in ("group", "pid", "donor"))
        assert address["page_png"] == row["photo"] and len(row["items"]) == 2
        assert address["questions"] == [
            dict(id=q["id"], png=q["png"]) for q in row["items"]
        ]
    a, prior, _ = e.plan(old.read("export", s.EXPORTED))
    assert panel["primary"] == s_parent()
    return {"tc": (panel, pages, s), "retained": (a, prior, old)}


def s_parent():
    return old.read("export", s.EXPORTED)["reservation"]


def survey(layout):
    for new in (False, True):
        for key, (panel, rows, store) in layout.items():
            if key == "retained" and not new:
                continue
            yield new, key, store.file(panel, ro.PAGES), rows


def tasks(rows, group, new):
    for page in rows:
        era = page["lang"] if group == "retained" else "tc"
        for mode in NEW if new else OLD:
            for i in (0, 1):
                surface = "typed" if mode.startswith("typed") else "print"
                case = dict(
                    **e.address(page, i, surface),
                    mode=mode,
                    subject=era,
                    mapped=mode in ("joint", "alias", "typed_alias"),
                )
                yield page, case


def execute(layout, data, t, out, seen, counter, runtime):
    for update, key, path, rows in survey(layout):
        pages = {v["pid"]: v for v in rows}
        assert len(pages) == len(rows)
        with driver.session(data, update) as (stats, ask), ZipFile(path) as pics:
            start = perf_counter()
            before = counter.total()
            for _, case in tasks(rows, key, update):
                rec = e.send(
                    lambda x: ask(dict(**x, mapped=case["mapped"])), pics, case, pages
                )
                raw = rec.pop("eqr", None)
                if raw:
                    assert rec["reused"] and rec["inputsSeen"] is not None
                    payload = base64.b64decode(raw, validate=True)
                    k = rec["packet"] = c.digest(payload)
                    if k not in seen:
                        out.writestr(ZipInfo(k + ".eqr"), payload)
                        seen.add(k)
                assert bool(raw) == (rec["status"] == "chosen")
                counter[rec["status"]] += 1
                if counter.total() % 48 == 0:
                    print(
                        "browser",
                        key,
                        case["mode"],
                        counter.total(),
                        round(c.cost(t)["wall_s"], 2),
                        flush=True,
                    )
                yield rec
            runtime.append(
                dict(
                    camera="new" if update else "original",
                    collection=key,
                    rows=counter.total() - before,
                    load=stats,
                    seconds=perf_counter() - start,
                )
            )


def main(pin, first):
    t, b = s.begin(
        "outputs",
        s.R / "emit.py",
        *driver.SOURCES,
        *origin.SOURCES,
        old.R / "emit.py",
        old.R / "reserve.py",
        c.check(s.path("export"), pin),
        c.check(old.path("outputs"), first),
    )
    prior = old.read("outputs", first)
    data = s.read("export", pin)
    assert prior["export"] == s.EXPORTED
    assert prior["sha"] == data["base"]["sha"]
    layout = arrangements(data["reservation"])
    counter = Counter()
    runtime = []
    seen = set()
    with ZipFile(s.W / INK, "x") as out:
        files = {
            LOG: c.rows(
                s.W / LOG, execute(layout, data, t, out, seen, counter, runtime)
            )
        }
    total = len(layout["tc"][1]) * 12 + len(layout["retained"][1]) * 4
    assert counter.total() == total and len(runtime) == 3
    files[INK] = c.sha(s.W / INK)
    s.finish(
        "outputs",
        t,
        b,
        files=files,
        export=pin,
        reservation=data["reservation"],
        runtime=runtime,
        counts=counter,
        expected=total,
        packets=len(seen),
        sha=data["model"]["sha"],
        original=first,
        base=data["base"]["sha"],
        engine=data["parts"]["engine"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
