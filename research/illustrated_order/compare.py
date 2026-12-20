"""Run the fixed whole-page competitors on the separate photographed requests.

The original book writer supplies responses for non-history dispatches.
The subsequently trained deletion writer is the previous timeline model.
"""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from equisymbol.visual_dialogue import library, surface
from research.visual_dialogue import device, responses
from research.visual_library import capture as first, ledger
from research.script_history import capture as learned, records
from . import choose as d
from .choose import v, c

OLD = "16eff5ce184f3c92dd5a4c794ab4c12e960e26514577ff85b0c614087a7384ee"
BOOKS = "7151e13475d24577eb859312680c3d4242d8b1c253bef865f96e3a8e838fd781"
HOME = d.W / "controls"
OUT = d.E / "controls.json"
MODES = ("original", "remove")


def earlier():
    auth = c.read(records.SEAL, OLD)
    files, group, models = learned.inputs(*auth["inputs"])
    assert auth["bindings"] == files
    lib = c.read(first.SEAL, BOOKS)
    expected, _, review = first.inputs(lib["fit"])
    assert lib["bindings"] == expected
    assert lib["fit"] == auth["inputs"][1]
    assert group[-224:] == review and lib["requests"] == d.history.LIB
    return files, group, models, auth, lib


def pins(source):
    files, _, models, auth, lib = earlier()
    assert c.read(d.OUT, source)["bindings"] == d.pins()
    files = {
        **files,
        **d.pins(),
        str(d.OUT): source,
        str(records.SEAL): OLD,
        str(first.SEAL): BOOKS,
        **{
            str(records.locations(k)[0]): auth["replies"][records.ARMS.index(k)]
            for k in MODES
        },
        str(ledger.locations("adapted")[0]): lib["releases"]["adapted"],
        **c.pins([d.R / "compare.py"]),
    }
    c.verify(files)
    return files, models


def old_outputs():
    files, rows, _, auth, lib = earlier()
    items = {}
    for key in MODES:
        log = records.read(key, auth["replies"][records.ARMS.index(key)], files, rows)
        items[key] = log[:-224]
    old = ledger.verify(
        "adapted", lib["releases"]["adapted"], lib["bindings"], rows[-224:]
    )
    return rows[:-224], items, rows[-224:], old


def predict(source):
    start = c.start()
    if HOME.exists() or OUT.exists():
        raise FileExistsError(HOME)
    bindings, models = pins(source)
    rows = d.inputs(source)
    costs = {}
    notes = {}
    with TemporaryDirectory(dir=d.W) as tmp, v.library() as book:
        root = Path(tmp) / "it"
        root.mkdir()
        surface.partner()
        proc = learned.prepare.views.processor()
        with device.open_reader(costs) as trunk:
            for key in MODES:
                spec = models[key]
                net = learned.load(trunk, key, spec)
                origin = root / key
                origin.mkdir()
                seen = set()
                counts = Counter()
                items, times = [], []
                begin = device.tick()
                with ZipFile(origin / ledger.FILES[1], "x") as out:
                    for i, row in enumerate(rows, 1):
                        rec, t = learned.write(
                            book, proc, trunk, net, row, out, seen, counts
                        )
                        items.append(rec)
                        times.append(t)
                        if i == 1 or i % 8 == 0:
                            print(
                                key,
                                i,
                                len(seen),
                                round(device.tick() - begin, 2),
                                flush=True,
                            )
                assert counts["new"] == len(rows) * 4 and not counts["earlier"]
                c.rows(origin / ledger.FILES[0], items)
                c.rows(origin / ledger.FILES[2], times)
                notes[key] = dict(
                    weights=spec["weights"],
                    files={k: c.sha(origin / k) for k in ledger.FILES},
                    counts=counts,
                    packets=len(seen),
                    seconds={
                        name: sum(r[name] for r in times)
                        for name in times[0]
                        if name != "rank"
                    },
                )
                del net
        assert all(costs["base"] == models[k]["gpu"]["base"] for k in MODES)
        c.verify(bindings)
        root.rename(HOME)
    receipt = dict(
        source=source,
        bindings=bindings,
        models=notes,
        performance=costs,
        cost=c.cost(start),
    )
    print("sealed", c.save(OUT, receipt), costs["operation_s"], flush=True)


def inputs(pin):
    note = c.read(OUT, pin)
    files, models = pins(note["source"])
    assert note["bindings"] == files
    rows = d.inputs(note["source"])
    outputs = {}
    for key in MODES:
        item = note["models"][key]
        assert item["weights"] == models[key]["weights"] and set(item["files"]) == set(
            ledger.FILES
        )
        root = HOME / key
        for name, val in item["files"].items():
            c.check(root / name, val)
        turns = ledger.FILES[0]
        outputs[key] = list(c.consume(root / turns, item["files"][turns]))
        assert len(outputs[key]) == len(rows)
    return rows, outputs


def verify(pin):
    note = c.read(OUT, pin)
    rows, outputs = inputs(pin)
    with v.library() as book:
        for key in MODES:
            item = note["models"][key]
            root = HOME / key
            seen = set()
            counts = Counter()
            times = ledger.FILES[2]
            with ZipFile(root / ledger.FILES[1]) as z:
                for row, call, t in zip(
                    rows,
                    outputs[key],
                    c.consume(root / times, item["files"][times]),
                    strict=True,
                ):
                    assert (
                        call["source"] == records.identity(row)
                        and row["rank"] == t["rank"]
                    )
                    supplied = records.supplied(book, row)
                    for q, r in zip(row["questions"], call["turns"], strict=True):
                        assert (
                            r["question"] == q["question"]
                            and r["title"]["limit"] == records.columns.MAX_TITLE
                        )
                        ledger.picture(q)
                        title = responses.replay(z, r["title"], seen)
                        page, status = library.read_page(book, title)
                        assert status == r["status"] and set(r["views"]) == set(
                            records.VIEWS
                        )
                        for view, table in {"actual": page, **supplied}.items():
                            answer = r["views"][view]
                            if table is None:
                                assert view == "actual" and answer is None
                                continue
                            assert answer["input"] == ledger.summary(
                                table, view == "blind"
                            )
                            ledger.replay(z, seen, answer["answer"], table)
                            counts[view] += 1
                        counts["new"] += 1
                assert len(seen) == len(z.namelist()) == item["packets"] and {
                    s + ".eqg" for s in seen
                } == set(z.namelist())
            assert counts == item["counts"]
    return rows, outputs


if __name__ == "__main__":
    predict(*sys.argv[1:])
