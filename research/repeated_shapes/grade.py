"""Compare local readings with correctly and incorrectly grouped ones."""

from collections import Counter
import sys
from zipfile import ZipFile

import numpy as np

from research.ink_pressure import grade as prior
from research.local_glance import grade as old
from . import reserve, study as s, emit as p
from .study import c

LOG = "measurements.gz"
COLUMNS = prior.COLUMNS
FACES = ("intact",)


def material(pop):
    docs = reserve.inputs(pop)
    labels = {r["id"]: r for r in s.rows(pop, reserve.GOLD)}
    assert set(labels) == {d["id"] for d in docs}
    assert all(len(r["targets"]) == 2 for r in labels.values())
    return docs, labels


def measure(closure):
    docs, labels = material(s.read("population", closure["population"]))
    doc = s.read("read", closure["read"])
    with ZipFile(s.file(doc, p.ZIP)) as z:
        for raw in s.rows(doc, p.LOG):
            group = raw["group"]
            row = old.ref.once(raw, docs, labels, z)
            page = docs[raw["read"]]["passage"]
            text = docs[row["i"]]
            things = [page, *text["questions"]]
            fields = []
            for optical, printed in zip(raw["fields"], things, strict=True):
                edits, marks = old.pixel.errors(
                    None if optical is None else optical["tape"], printed, z
                )
                fields.append(
                    dict(
                        edits=edits,
                        marks=marks,
                        failed=optical is None,
                        changes=0 if optical is None else optical["changed"],
                        stats={} if optical is None else optical["costs"],
                    )
                )
            # Count one passage plus both questions, including a field read before
            # a later refusal. The reader may reuse its page at the second turn.
            row.update(
                edits=sum(f["edits"] for f in fields),
                marks=sum(f["marks"] for f in fields),
            )
            scores = legacy = None
            if group in FACES:
                assert text["passage"] == page
                frame = reserve.paper.centres(page, row["view"].split("_")[0])
                marks = [
                    prior.marks(e, page, t, frame)
                    for e, t in zip(
                        raw["events"], labels[row["id"]]["targets"], strict=True
                    )
                ]
                scores, legacy = map(list, zip(*marks, strict=True))
                assert all(
                    not hit or v["exact"]
                    for hit, v in zip(scores, row["events"], strict=True)
                )
            yield dict(
                row,
                group=group,
                mode=raw["method"],
                placed=scores,
                legacy=legacy,
                fields=fields,
                replies=[a.get("answer", {}).get("sha") for a in raw["events"]],
                originals=[a.get("original", {}).get("sha") for a in raw["events"]],
            )


def numbers(rows):
    record = prior.numbers(rows)
    parts = {}
    for key, indices in {"page": (0,), "question": (1, 2)}.items():
        group = [r["fields"][i] for r in rows for i in indices]
        counts = Counter()
        for f in group:
            counts.update(f["stats"])
        parts[key] = dict(
            n=len(group),
            stats=counts,
            **{
                k: sum(v[k] for v in group)
                for k in ("edits", "marks", "failed", "changes")
            },
        )
    record["fields"] = parts
    return record


order = prior.order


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
    for name in ("page", "question", "both"):
        use = {"page": [0], "question": [1, 2], "both": [0, 1, 2]}[name]
        changes = [
            b["fields"][i]["edits"] - a["fields"][i]["edits"]
            for a, b in pairs
            for i in use
        ]
        table[name + "_edits"] = dict(
            fewer=sum(u > 0 for u in changes),
            more=sum(u < 0 for u in changes),
            tied=changes.count(0),
            added=-sum(u for u in changes if u < 0),
            removed=sum(u for u in changes if u > 0),
        )
    if "located" in table:
        gain = [
            int(x) - int(y)
            for a, b in pairs
            for x, y in zip(a["placed"], b["placed"], strict=True)
        ]
        table["located_gains"] = gain.count(1)
        table["located_losses"] = gain.count(-1)
    return table


def results(rows, n):
    summary = {}
    differences = {}
    for group, count in dict(intact=n, other=n).items():
        modes = ("local", "shift", "shared")
        views = sorted({r["view"] for r in rows if r["group"] == group})
        assert len(views) == 2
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


def decision(diffs):
    comparison = diffs["intact"]
    controls = [comparison["shared_vs_" + k] for k in ("local", "shift")]
    read = all(v["all"]["edit_reduction"][1] > 0 for v in controls)
    preserve = all(v["edit_reduction"][0] >= 0 for v in controls[0]["views"].values())
    answer = all(
        v["all"][metric][1] > 0 for v in controls for metric in ("exact", "located")
    )
    grounded = comparison["shared_vs_other"]["all"]["exact"][1] > 0
    faces = all(v["exact"][0] > 0 for v in controls[0]["views"].values())
    return dict(
        read=read and preserve,
        edit=read,
        preserve=preserve,
        answer=answer and grounded,
        controls=answer,
        exchange=grounded,
        both_faces=faces,
        pending=read and preserve and answer and grounded and faces,
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "freeze.py",
        s.ph.R / "grade.py",
        "research/local_glance/grade.py",
        "research/two_sided_ink/grade.py",
        "research/paired_type/grade.py",
        "research/stream_camera/grade.py",
        c.check(s.path("freeze"), pin),
    )
    closure = s.read("freeze", pin)
    pop = s.read("population", closure["population"])
    rows = list(measure(closure))
    assert len(rows) == pop["selected"] * 12
    saved = c.rows(s.W / LOG, rows)
    summary, diffs = results(rows, pop["selected"])
    s.finish(
        "result",
        t,
        b,
        freeze=pin,
        summary=summary,
        differences=diffs,
        decision=decision(diffs),
        files={LOG: saved},
        sessions=len(rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
