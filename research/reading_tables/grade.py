"""Join the original tables only after authenticated closure. Count all failures."""

import sys
from collections import Counter, defaultdict
from unicodedata import normalize
import numpy as np
from . import study as s, jobs, freeze
from .study import c
from .panel import paragraph, tsv
from .selection import text
from equisymbol.reading_tables import stream

PHONE = ("office", "local")


def normal(v):
    return "".join(normalize("NFKC", v).split())


def digits(v):
    return "".join(x for x in normal(v) if x.isdecimal())


def good(value, expected, field):
    if field in PHONE and digits(expected):
        return digits(value) == digits(expected)
    return normal(value) == normal(expected)


def inside(box, pos):
    if not pos:
        return False
    left, t, r, b = pos[:4]
    return (
        box[0] - 4 <= (left + r) / 2 <= box[2] + 4
        and box[1] - 4 <= (t + b) / 2 <= box[3] + 4
    )


def anatomy():
    panel = s.read("panel", jobs.PANEL)
    capture = s.read("capture", panel["capture"])
    pages = c.read(s.W / "reserve.json", capture["files"]["reserve.json"])
    grid = {row["index"]: row for row in pages}
    truths = {}
    for q in s.lines("reserve-jobs.jsonl.gz", panel):
        page = grid[q["index"]]
        k = q["row"]
        label = key = box = where = None
        different = False
        if k is not None:
            value = page["rows"][k]
            label = value[q["role"]]["text"]
            box = value[q["role"]]["box"]
            where = (k + 1, s.CELLS.index(q["role"]))
            key = (k + 1, s.CELLS.index("name"))
            different = digits(value["local"]["text"]) != digits(
                value["office"]["text"]
            )
        raw = tsv(page)
        truths["h-" + q["id"]] = dict(
            dataset="hall_" + q["lang"],
            unit=page["district"],
            row=k,
            role=q["role"] if k is not None else "absent",
            key=key,
            field=where,
            box=box,
            label=label,
            typed=raw,
            different=different,
            n=len(page["rows"]),
            columns=len(s.CELLS),
            origin=page["sha"],
        )
    screen = s.read("screens", jobs.SCREENS)
    chosen = s.read("selection", screen["selection"])
    for src, pic in zip(
        s.lines("wiki-dev.jsonl.gz", chosen),
        s.lines("wiki-pictures.jsonl.gz", screen),
        strict=True,
    ):
        i, k, j = src["at"]
        grid = src["grid"]
        assert src["id"] == pic["id"] and all(len(r) == len(grid[0]) for r in grid)
        truths["w-" + str(src["example"])] = dict(
            dataset="wiki",
            unit=src["example"],
            row=i - 1,
            role="value",
            key=(i, k),
            field=(i, j),
            box=pic["boxes"][i][j],
            label=grid[i][j],
            typed=text(grid),
            different=False,
            n=len(grid) - 1,
            columns=len(grid[0]),
            origin=pic["sha"],
        )
    return truths


def shift(index, t, rotate):
    r, k = index
    return (t["n"] + 1 - r, t["columns"] - 1 - k) if rotate else index


def grade(record, t):
    screen = record["view"] in ("picture", "uncorrected")
    perm = record["view"] == "permuted"
    raw = jobs.change(t["typed"]) if perm else t["typed"]
    assert record["screen"] == t["origin"]
    if not screen:
        assert record["source"] == c.digest(raw)
    absent = t["row"] is None
    fields = [
        "error",
        "declined",
        "issued",
        "complete",
        "refused",
        "literal",
        "normalized",
        "correct",
        "located",
        "right_cell",
        "key_correct",
        "column_correct",
        "entity_correct",
        "both_tracks",
        "exact_reading",
        "proper_shape",
        "lookup_given_readable",
    ]
    g = Counter({k: 0 for k in fields})
    g.update(requests=1, positive=int(not absent), absent=int(absent))
    result = dict(
        id=record["id"],
        unit=t["unit"],
        row=t["row"],
        dataset=t["dataset"],
        role=t["role"],
        arm=record["arm"],
        view=record["view"],
        different=t["different"],
        status="error",
        numbers=g,
    )
    if "error" in record:
        g["error"] = 1
        return result
    detail = record["trace"]
    result["status"] = detail["status"]
    answer = record["text"].get("answer", "")
    source = record["text"]["input"]
    bounds = detail.get("bounds")
    stop = detail.get("writing", {}).get("stop")
    complete = bool(
        answer
        and detail["status"] not in ("declined", "limit", "empty")
        and stop != "limit"
    )
    declined = not answer and detail["status"] == "declined"
    full = bool(answer and record["streams"]["answer"] == record["streams"]["citation"])
    g.update(
        declined=int(declined),
        issued=int(bool(answer)),
        complete=int(complete),
        refused=int(absent and declined),
        both_tracks=int(full),
    )
    if absent:
        return result
    target = t["label"]
    assert normal(target)
    key, field = (shift(t[name], t, perm) for name in ("key", "field"))
    if record["arm"] == "table":
        chart = detail["table"]
        right = chart["dimensions"] == [t["n"] + 1, t["columns"]]
        g["proper_shape"] = int(right)
        if right:
            grid = stream.grid(source)
            y, x = field
            g["exact_reading"] = int(good(grid[y][x].text, target, t["role"]))
            g["key_correct"] = int(tuple(chart.get("key") or []) == key)
            if chart.get("index"):
                row, col = chart["index"]
                g["entity_correct"] = int(row == y)
                g["column_correct"] = int(col == x)
                assert tuple(bounds) == grid[row][col].span
    if not complete:
        return result
    a, b = bounds
    g.update(
        literal=int(answer == target),
        normalized=int(normal(answer) == normal(target)),
        correct=int(good(answer, target, t["role"])),
    )
    if screen:
        coords = detail["picture"]["cuts"]
        marks = [coords[i] for i in range(a, b) if not source[i].isspace()]
        verified = bool(marks and all(inside(t["box"], point) for point in marks))
    else:
        # For a typography projection that loses positions, require a unique
        # recoverable range. Preserve one-for-one whitespace substitutions.
        y, x = field
        candidate = stream.grid(raw)[y][x]
        if t["dataset"] != "wiki":
            assert candidate.text == paragraph(target)
        verified = len(source) == len(raw) and candidate.span == (a, b)
    g.update(
        right_cell=int(verified),
        located=int(verified and g["correct"]),
        lookup_given_readable=int(verified and g["correct"] and g["exact_reading"]),
    )
    return result


def total(items):
    count = Counter()
    for q in items:
        count.update(q["numbers"])
    return dict(count)


def roll(items):
    profile = dict(
        summary=total(items),
        fields={
            r: total([v for v in items if v["role"] == r])
            for r in sorted({q["role"] for q in items})
        },
        statuses=Counter(v["status"] for v in items),
    )
    if items[0]["dataset"] == "wiki":
        return profile, None
    values = defaultdict(dict)
    for item in items:
        if item["row"] is not None:
            values[(item["unit"], item["row"])][item["role"]] = item
    table = {}
    for case, v in values.items():
        assert (
            set(v) == {"address", "local", "office"}
            and len(set(t["different"] for t in v.values())) == 1
        )
        hits = {n: t["numbers"]["located"] for n, t in v.items()}
        different = int(v["local"]["different"])
        table[case] = Counter(
            dict(
                n=1,
                both=hits["address"] * hits["local"],
                different=different,
                phone_pair=hits["local"] * hits["office"] * different,
                all=hits["local"] * hits["office"] * hits["address"],
                **hits,
            )
        )
    rows = Counter()
    districts = defaultdict(Counter)
    for (district, k), counts in table.items():
        rows.update(counts)
        districts[district].update(counts)
    profile.update(rows=rows, districts=districts)
    return profile, table


def compare(rows, other):
    assert rows.keys() == other.keys() and rows
    by_unit = defaultdict(list)
    changes = Counter()
    for k in sorted(rows):
        a, b = rows[k]["both"], other[k]["both"]
        by_unit[k[0]].append(a - b)
        changes[{1: "gains", -1: "losses", 0: "unchanged"}[a - b]] += 1
    values = [by_unit[u] for u in sorted(by_unit)]
    n = np.array(list(map(len, values)))
    a = np.array(list(map(sum, values)))
    rng = np.random.Generator(np.random.PCG64(20270103))
    ix = rng.integers(0, len(values), size=(10000, len(values)))
    sample = a[ix].sum(1) / n[ix].sum(1)
    return dict(
        districts=len(n),
        total=len(rows),
        delta=float(a.sum() / n.sum()),
        interval=np.percentile(sample, [2.5, 97.5]).tolist(),
        gains=changes["gains"],
        losses=changes["losses"],
    )


def main(pin):
    t, b, closed = s.begin(
        "grade",
        [
            s.R / "grade.py",
            s.R / "jobs.py",
            s.R / "freeze.py",
            s.R / "selection.py",
            s.R / "panel.py",
            s.E / "stream.py",
            s.path("capture"),
            s.path("screens"),
            s.path("panel"),
            s.path("selection"),
            s.path("jobs"),
        ],
        "freeze",
        pin,
    )
    assert closed["requests"] == freeze.JOBS
    modes = {a: s.read(a, h) for a, h in closed["modes"].items()}
    truths = anatomy()
    assert len(truths) == 352
    cases = []
    groups = defaultdict(list)
    for arm in jobs.MODES:
        for q in s.lines(arm + ".jsonl.gz", modes[arm]):
            graded = grade(q, truths[q["id"]])
            groups[(graded["dataset"], arm, q["view"])].append(graded)
            cases.append(graded)
    assert len(cases) == 2752 and len(
        {(r["arm"], r["view"], r["id"]) for r in cases}
    ) == len(cases)
    metrics = {}
    members = {}
    for (dataset, k, v), values in sorted(groups.items()):
        name = k + "_" + v
        profile, rows = roll(values)
        metrics.setdefault(dataset, {})[name] = profile
        if rows:
            members.setdefault(dataset, {})[name] = rows
    tests = {}
    decision = {}
    for d, refs in members.items():
        candidate = refs["table_picture"]
        tests[d] = {
            k: compare(candidate, r) for k, r in refs.items() if k != "table_picture"
        }
        info = metrics[d]["table_picture"]
        decision[d] = dict(
            advantage=tests[d]["page_picture"]["interval"][0] > 0,
            quality=info["rows"]["both"] * 5 >= 4 * info["rows"]["n"],
            refusals=info["summary"]["refused"] * 5 >= 4 * info["summary"]["absent"],
            replay=closed["audited"]["table"]["complete_span"]
            == closed["audited"]["table"]["both_tracks"],
        )
        print(d, info["rows"], tests[d]["page_picture"], decision[d], flush=True)
    labels = {"grades.jsonl.gz": c.rows(s.W / "grades.jsonl.gz", cases)}
    assert set(decision) == {"hall_en", "hall_tc"}
    s.finish(
        "grade",
        t,
        b,
        labels,
        freeze=pin,
        counts=metrics,
        contrasts=tests,
        criteria=decision,
        eligible=all(all(q.values()) for q in decision.values()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
