"""Score exact quotations and physical location on matched pages. One vote per document."""

import sys
from zipfile import ZipFile
import numpy as np

from research.local_glance import grade as old
from . import emit as p, reserve, study as s
from .study import c

LOG = "measurements.gz"
FACES = ("story", "transfer", "stream", "intact")
JOINS = ("intact", "typed", "other")
COLUMNS = (*old.previous.NAMES, "located", "old_location")


def material(pop):
    docs = reserve.inputs(pop)
    labels = {r["id"]: r for r in s.rows(pop, reserve.GOLD)}
    assert len(labels) == len(docs)
    assert all(d["id"] in labels and len(labels[d["id"]]["targets"]) == 2 for d in docs)
    return (*old.previous.sources(), (docs, labels))


def pair(collections, key):
    return collections[2 if key in JOINS else int(key in ("story", "transfer"))]


def positions(group, page, face):
    if group == "intact":
        return reserve.paper.centres(page, face)
    if group == "transfer":
        return p.old.print_faces.centres(page, face)
    return old.previous.centres(page, face, group == "story")


def marks(event, page, truth, frame):
    if event["stop"] != "complete" or event["word"] is not None:
        return False, False
    chosen = old.pixel.positions(page, frame, event["boxes"])
    placed = legacy = False
    for i, j in truth:
        if not old.ref.evaluate(event["answer"]["text"], [page[i:j]], "zh")[0]:
            continue
        want = {k for k in range(i, j) if not page[k].isspace()}
        common = len(want & chosen)
        if not common:
            continue
        placed |= 5 * common >= 4 * len(want | chosen)
        legacy |= 5 * common >= 4 * max(len(want), len(chosen))
    assert not placed or legacy
    return placed, legacy


def measure(closure):
    pop = s.read("population", closure["population"])
    data = material(pop)
    for name, pin in closure["readings"].items():
        doc = s.read(p.READS[name], pin)
        with ZipFile(s.file(doc, doc["archive"])) as z:
            for raw in s.rows(doc, doc["log"]):
                group = raw["group"]
                docs, labels = pair(data, group)
                row = old.ref.once(raw, docs, labels, z)
                grades = prior = None
                if group in FACES:
                    text = docs[row["i"]]["passage"]
                    layout = positions(group, text, row["view"].split("_")[0])
                    grade = [
                        marks(event, text, truth, layout)
                        for event, truth in zip(
                            raw["events"], labels[row["id"]]["targets"], strict=True
                        )
                    ]
                    grades, prior = map(list, zip(*grade, strict=True))
                    assert all(
                        not ok or e["exact"]
                        for ok, e in zip(grades, row["events"], strict=True)
                    )
                yield dict(
                    row,
                    group=group,
                    mode=raw["method"],
                    placed=grades,
                    legacy=prior,
                    replies=[e.get("answer", {}).get("sha") for e in raw["events"]],
                    originals=[e.get("original", {}).get("sha") for e in raw["events"]],
                )


def numbers(rows):
    record = old.whole(rows)
    record["old_location"] = (
        None if rows[0]["legacy"] is None else sum(sum(r["legacy"]) for r in rows)
    )
    return record


def order(rows, group, mode, view=None):
    use = [
        r
        for r in rows
        if (group, mode) == (r["group"], r["mode"]) and view in (None, r["view"])
    ]
    return sorted(use, key=lambda r: (r["i"], r["view"]))


def diff(left, right):
    pairs = list(zip(left, right, strict=True))
    assert all(
        a["id"] == b["id"] and a["i"] == b["i"] and a["view"] == b["view"]
        for a, b in pairs
    )
    n = len({a["i"] for a in left})
    assert len(left) in (n, n * 2)
    x = np.stack([old.ref.indicators(a) - old.ref.indicators(b) for a, b in pairs])
    x[:, -1] *= -1
    cols = COLUMNS[:-2]
    if left[0]["placed"] is not None and right[0]["placed"] is not None:
        x = np.column_stack(
            [
                x,
                *[
                    [(sum(a[k]) - sum(b[k])) / 2 for a, b in pairs]
                    for k in ("placed", "legacy")
                ],
            ]
        )
        cols = COLUMNS
    passage = x.reshape(n, -1, len(cols)).mean(1)
    draw = np.random.default_rng(s.SEED).integers(n, size=(10000, n))
    counts = np.apply_along_axis(np.bincount, 1, draw, minlength=n)
    lo, hi = np.percentile(counts @ passage / n, [2.5, 97.5], axis=0)
    table = dict(
        zip(cols, np.stack([passage.mean(0), lo, hi], axis=1).tolist(), strict=True)
    )
    flips = [
        int(u["exact"]) - int(v["exact"])
        for a, b in pairs
        for u, v in zip(a["events"], b["events"], strict=True)
    ]
    table.update(n=n, gains=flips.count(1), losses=flips.count(-1))
    return table


def results(rows, n):
    summary = {}
    differences = {}
    for group, count in dict(p.EARLIER, intact=n, other=n, typed=n).items():
        modes = s.SESSIONS if group != "typed" else ("typed",)
        views = sorted({r["view"] for r in rows if r["group"] == group})
        assert len(views) == (1 if group == "typed" else 2)
        summary[group], differences[group] = {}, {}
        for mode in modes:
            records = order(rows, group, mode)
            assert (
                len({(r["id"], r["view"]) for r in records})
                == len(records)
                == len(views) * count
            )
            assert all(len(order(rows, group, mode, v)) == count for v in views)
            summary[group][mode] = dict(
                all=numbers(records),
                views={v: numbers(order(rows, group, mode, v)) for v in views},
            )
            rivals = [(group, control) for control in modes[: modes.index(mode)]]
            if group == "intact":
                rivals.append(("other", mode))
            for which, control in rivals:
                key = mode + "_vs_" + ("other" if group != which else control)
                differences[group][key] = dict(
                    all=diff(records, order(rows, which, control)),
                    views={
                        v: diff(
                            order(rows, group, mode, v), order(rows, which, control, v)
                        )
                        for v in views
                    },
                )
    return summary, differences


def decision(summary, differences, enough):
    outcome = {}
    for candidate, control in zip(s.ARMS, s.SESSIONS[:-1], strict=True):
        main = differences["intact"][candidate + "_vs_" + control]
        delta = main["all"]
        disp = differences["intact"][candidate + "_vs_other"]["all"]
        gains = all(delta[k][1] > 0 for k in ("exact", "located", "edit_reduction"))
        # Apply the application criteria to changes relative to the installed Hands eye.
        old = differences["intact"][candidate + "_vs_hands"]
        faces = all(r["exact"][0] > 0 for r in old["views"].values())
        retention = all(
            differences[language][candidate + "_vs_hands"]["all"]["exact"][0] >= -0.03
            for language in ("en", "zh")
        )
        complete = all(
            summary[g][candidate]["all"]["means"]["delivery"] >= 0.97
            for g in (*p.EARLIER, "intact")
        )
        transfer = enough and gains and disp["exact"][1] > 0
        outcome[candidate] = dict(
            transfer=transfer,
            gain=gains,
            source=disp["exact"][1] > 0,
            faces=faces,
            delivery=complete,
            retention=retention,
            app=transfer and faces and complete and retention,
        )
    a, b = outcome["pressure"], outcome["predict"]
    recommendation = None
    if a["transfer"]:
        if b["app"]:
            recommendation = "predict"
        elif a["app"]:
            recommendation = "pressure"
    return dict(qualified=enough, tests=outcome, pending_recount=recommendation)


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "freeze.py",
        p.ref.R / "grade.py",
        "research/two_sided_ink/grade.py",
        "research/paired_type/grade.py",
        "research/stream_camera/grade.py",
        c.check(s.path("freeze"), pin),
    )
    closure = s.read("freeze", pin)
    pop = s.read("population", closure["population"])
    data = list(measure(closure))
    saved = c.rows(s.W / LOG, data)
    summary, diffs = results(data, pop["selected"])
    release = decision(summary, diffs, pop["eligible_for_transfer"])
    s.finish(
        "result",
        t,
        b,
        freeze=pin,
        summary=summary,
        differences=diffs,
        decision=release,
        files={LOG: saved},
        sessions=len(data),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
