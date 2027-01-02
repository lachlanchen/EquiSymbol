"""Compare literal fields and transferred drawings, then score the surrounding Chinese."""

from collections import Counter, defaultdict
from statistics import mean
import sys
import numpy as np
from equisymbol.local_glyphs import symbols
from research.ink_translation.grade import measures
from . import study as s, course, emit, verify, census, pictures
from .study import c

SCORES = "scores.jsonl.gz"
FIELDS = (
    "fields",
    "multiset",
    "stopped",
    "exact",
    "order",
    "pooled",
    "bare",
    "copied",
    "pictured",
)
SEED = 20270103


def text_parts(text, marked):
    items = [(i, j, word) for i, j, word in symbols.fields(text)]
    locations = [i for i, v in enumerate(text) if v == symbols.OPAQUE]
    for i, pair in zip(locations, marked, strict=True):
        items.append((i, i + 1, tuple(pair)))
    items.sort()
    last = 0
    clean = []
    seq = []
    for i, j, token in items:
        assert i >= last
        clean.append(text[last:i])
        seq.append(token)
        last = j
    clean.append(text[last:])
    return seq, "".join(clean)


def decode(text, marked, inverse):
    it = iter(marked)
    return "".join(
        inverse.get(tuple(next(it)), ch) if ch == symbols.OPAQUE else ch for ch in text
    )


def terms(origin, dest, group, shapes):
    shift = {"drawn": 0, "turned": 1}.get(group)
    assigned = {}
    keys = symbols.names(origin)
    if shift is not None:
        for index, word in enumerate(dict.fromkeys(keys)):
            token = shapes[shift + index]
            assigned[word] = (token, token)
    proposed, clean = text_parts(dest, [])
    expect = [assigned.get(k, k) for k in proposed]
    naive = [assigned.get(k, k) for k in keys]
    return dict(
        expect=expect,
        clean=clean,
        naive=naive,
        inverse={v: k for k, v in assigned.items()},
        distinct=len(set(keys)),
        repeated=len(keys) > len(set(keys)),
    )


def score(row, expected, reference):
    got, clean = text_parts(row["display"], row["hidden"])
    target = expected["expect"]
    guessed = decode(row["display"], row["hidden"], expected["inverse"])
    translated = measures(guessed, reference)
    wanted = [k for k in target if isinstance(k, tuple)]
    visible = [k for k in got if isinstance(k, tuple)]
    finished = row["stop"] == "eos" and bool(guessed.strip())
    return dict(
        stopped=finished,
        order=translated["order"],
        pooled=translated["pooled"],
        bare=measures(clean, expected["clean"])["order"],
        fields=finished and got == target,
        multiset=finished and Counter(got) == Counter(target),
        exact=finished and got == target and reference == guessed,
        copied=got == expected["naive"],
        pictured=finished and bool(wanted) and visible == wanted,
        drawings=len(visible),
        wanted=len(wanted),
        status=row["stop"],
        packet=row["packet"],
    )


def join(pin):
    doc = s.read("verification", pin)
    assert doc["counts"]["cases"] == 4992
    archive = s.read("outputs", doc["outputs"])
    s.file(archive, emit.FILES)
    s.file(archive, emit.DATA)
    data = {}
    for row in s.rows(doc, verify.DATA):
        key = row["id"], row["group"], row["system"]
        assert key not in data
        data[key] = row
    assert len(data) == 4992
    original, signs = pictures.setup()
    shapes = [v.digest for v in signs]
    records = defaultdict(list)
    for i, (src, ref, manifest) in enumerate(
        zip(
            pictures.ask(original),
            s.rows(original, census.ANSWER),
            original["roster"],
            strict=True,
        )
    ):
        assert (
            ref["id"] == src["id"]
            and census.identity(ref["target"]) == manifest["reference"]
        )
        for group in pictures.GROUPS[: 4 if i < 128 else 3]:
            conditions = terms(src["source"], ref["target"], group, shapes)
            methods = {}
            for kind in emit.KINDS:
                line = data.pop((src["id"], group, kind))
                assert line["family"] == src["family"]
                methods[kind] = score(line, conditions, ref["target"])
            records[group].append(
                dict(
                    id=src["id"],
                    family=src["family"],
                    group=group,
                    distinct=conditions["distinct"],
                    repeated=conditions["repeated"],
                    changed=conditions["naive"] != conditions["expect"],
                    needs=bool(conditions["expect"]),
                    recovered=symbols.names(line["reading"])
                    == symbols.names(src["source"]),
                    methods=methods,
                )
            )
    assert not data
    return records, doc


def summary(rows):
    if not rows:
        return None
    systems = {}
    for name in emit.KINDS:
        items = [v["methods"][name] for v in rows]
        systems[name] = {
            k: (
                mean(v[k] for v in items)
                if k in ("order", "bare", "pooled")
                else sum(v[k] for v in items)
            )
            for k in FIELDS
        }
        systems[name].update(
            status=dict(Counter(v["status"] for v in items)),
            returned=sum(z["drawings"] for z in items),
        )
    return dict(
        rows=len(rows),
        families=len({r["family"] for r in rows}),
        methods=systems,
        naive=sum(not r["changed"] for r in rows),
        wanted=sum(r["methods"]["frame"]["wanted"] for r in rows),
        seen=sum(r["recovered"] for r in rows),
    )


def compare(rows):
    families = sorted(set(x["family"] for x in rows))
    n = len(families)
    order = {k: i for i, k in enumerate(families)}
    sub = np.array([order[x["family"]] for x in rows])
    counts = np.bincount(sub)
    ids = np.random.default_rng(SEED).integers(0, n, (10000, n))
    denom = counts[ids].sum(1)
    outcome = {}
    for control in ("frozen", "free"):

        def measure(field):
            a = [r["methods"]["frame"][field] for r in rows]
            b = [r["methods"][control][field] for r in rows]
            d = np.array(a, dtype=float) - np.array(b, dtype=float)
            diff = np.bincount(sub, weights=d)
            draws = diff[ids].sum(1) / denom
            return dict(
                mean=float(d.mean()),
                ci=np.quantile(draws, [0.025, 0.975]).tolist(),
                gains=int(np.sum(d > 0)),
                losses=int(np.sum(d < 0)),
            )

        outcome[control] = {k: measure(k) for k in FIELDS}
    return outcome


def panel(rows):
    return dict(
        all=summary(rows),
        multiple=summary([v for v in rows if v["distinct"] > 1]),
        repeating=summary([v for v in rows if v["repeated"]]),
        changed=summary([v for v in rows if v["changed"]]),
        one=summary([v for v in rows if v["distinct"] == 1]),
        contrast=compare(rows),
    )


def gate(out, verification):
    tests = {}
    for name in ("typed", "drawn", "turned"):
        measure = out[name]["all"]
        current = measure["methods"]["frame"]
        tests[name + "_stop"] = current["stopped"] >= 0.95 * measure["rows"]
        tests[name + "_field"] = current["fields"] >= 0.8 * measure["rows"]
        if name != "typed":
            tests[name + "_gain"] = (
                out[name]["contrast"]["frozen"]["fields"]["ci"][0] > 0
            )
    comparisons = out["typed"]["contrast"]
    for against, table in comparisons.items():
        tests[against + "_language"] = table["order"]["ci"][0] > -0.02
    tests["free_fields"] = comparisons["free"]["fields"]["ci"][0] > -0.04
    tests["renaming"] = verification["counts"]["same_actions_frame"] == 512
    return tests


def cases(panels):
    examples = {}
    for name, rows in panels.items():

        def first(e):
            return next((x for x in rows if e(x["methods"])), None)

        examples[name] = dict(
            first=rows[0],
            hit=first(lambda z: z["frame"]["fields"]),
            miss=first(lambda z: not z["frame"]["fields"]),
            gain=first(lambda z: z["frame"]["fields"] and not z["frozen"]["fields"]),
            loss=first(lambda z: z["frozen"]["fields"] and not z["frame"]["fields"]),
        )
    return examples


def main(pin):
    t, b = s.begin(
        "score",
        *course.files(),
        s.R / "grade.py",
        s.R / "verify.py",
        s.R / "pictures.py",
        s.R / "emit.py",
        s.fi.initial.R / "grade.py",
        s.path("verification"),
        s.path("outputs"),
    )
    groups, doc = join(pin)
    panels = {k: panel(rows) for k, rows in groups.items()}
    checks = gate(panels, doc)
    print(checks, flush=True)
    for k, tally in panels.items():
        print(
            k,
            [
                (x, v["fields"], round(v["order"], 4))
                for x, v in tally["all"]["methods"].items()
            ],
            flush=True,
        )
    private = cases(groups)
    files = {
        SCORES: c.rows(s.W / SCORES, (z for v in groups.values() for z in v)),
        "first.json": c.save(s.W / "first.json", private),
    }
    s.finish(
        "score",
        t,
        b,
        files=files,
        verification=pin,
        panels=panels,
        criteria=checks,
        advance=all(checks.values()),
        seed=SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
