"""Image-grouped scheduling and physically addressed decision records."""

from collections import defaultdict
from equisymbol.visual_dialogue import (
    diagram_reader as t,
    diagram_coupling as d,
    diagram_three as three,
)

from research.visual_dialogue import common as c

PAIR = ("printed", "typed")
CROSS = ("p1", "p2", "p3")
TOGETHER = ("t1", "t2", "t3")
OTHER = ("d0", "d1", "d2", "d3")
ORDER = (*PAIR, *CROSS, *TOGETHER, *OTHER)
N_CHECK = 16


def names(arm):
    return ORDER if arm == "ink" else PAIR


def views(arm):
    result = {"printed": ("printed",), "typed": ("typed",)}
    if arm == "ink":
        result.update(
            crossed=("printed", *CROSS),
            conventional=("printed", *TOGETHER),
            exchanged=OTHER,
        )
        q = result["crossed"]
        for k in range(4):
            result[f"omit{k}"] = tuple(q[i] for i in three.remaining(k))
    return result


def schedule(rows, arm):
    """Calculate a page once. Reuse the exact prefix even for an exchange."""
    groups = {}
    for x in rows:
        groups.setdefault(x["rgb"], [])
    for x in rows:
        rgb = x["rgb"]
        i = x["row"]
        groups[rgb].append((i, PAIR))
        if arm == "ink":
            groups[rgb].extend(((i, CROSS), (i, TOGETHER)))
            other = rows[x["donor"]]["rgb"]
            assert other != rgb
            groups[other].append((i, OTHER))
    return list(groups.items())


def check_rows(rows):
    first = {}
    for x in rows:
        first.setdefault(x["rgb"], x["row"])
    return list(first.values())[:N_CHECK]


def arrange(entries, rows, arm):
    collection = defaultdict(dict)
    for batch in entries:
        i = batch["row"]
        x = rows[i]
        views = tuple(batch["views"])
        want = rows[x["donor"]] if views == OTHER else x
        assert views in (PAIR, CROSS, TOGETHER, OTHER) and want["rgb"] == batch["rgb"]
        for tag, obs in zip(views, batch["measurements"], strict=True):
            if tag in collection[i]:
                raise ValueError("Repeated measurement")
            collection[i][tag] = obs
    assert len(collection) == len(rows)
    for i in range(len(rows)):
        assert collection[i].keys() == set(names(arm))
        yield collection[i]


def resolve(sheet, arm, code, row):
    """Save each model-issued physical address and each returned stream hash."""
    out = {}
    for k, labels in views(arm).items():
        values = [sheet[v]["utilities"] for v in labels]
        if k.startswith("omit"):
            scores = three.estimate(values, int(k[-1])).tolist()
            idx, command = code.choose(scores)
        else:
            choice = "crossed" if k == "exchanged" else k
            idx, command, scores = t.decide(code, values, choice)
        source = row["packets"][idx]
        out[k] = dict(
            index=idx,
            scores=scores,
            command=command.fingerprint,
            **{tag: source[tag] for tag in ("glyphs", "stream", "png")},
        )
    return out


def records(entries, rows, arm, code):
    for i, measure in enumerate(arrange(entries, rows, arm)):
        row = rows[i]
        dct = resolve(measure, arm, code, row)
        record = dict(
            row=i,
            rgb=row["rgb"],
            question=row["question"],
            source=row["source"],
            measure=measure,
            arms=dct,
        )
        if arm == "ink":
            z = [measure[v]["utilities"] for v in views(arm)["crossed"]]
            record.update(
                decomposition=d.decompose(z),
                identity=three.check(z),
                donor=row["donor"],
                replacement=rows[row["donor"]]["rgb"],
            )
        yield record


def checksum(source, arm, bindings):
    obj = (source, arm, bindings)
    return c.digest(c.orjson.dumps(obj, option=c.orjson.OPT_SORT_KEYS))
