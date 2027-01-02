"""Do answers follow a heading? Verify the label intervention, typed movement and reopened streams."""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from zipfile import ZipFile
import sys

import torch

from . import study as s, grade, freeze
from .study import c
from equisymbol.reading_tables import stream, identity, pattern, desk, selector
from equisymbol.letter_parts import port

REG = "82aaf3d6068ebffb8c47abb5b47709f79c0b3652cc0dcdc27d22bbc343c14592"


def proof(x, y, rename):
    """Test the strict sufficient margin on exact rational copies of the binary scores."""
    assert len(x) >= 2 and len(x) == len(y)
    target = {rename(k): Fraction(v) for k, v in x.items()}
    assert set(target) == set(y)
    delta = max(abs(Fraction(y[k]) - v) for k, v in target.items())
    best, second = sorted(target.values(), reverse=True)[:2]
    gap = best - second
    safe = gap > 2 * delta
    if safe:
        assert max(y, key=y.get) == max(target, key=target.get)
    return dict(drift=float(delta), gap=float(gap), certified=safe, tie=not gap)


@torch.inference_mode()
def weights(model, grid, q):
    page, phrase, _ = identity.pair_rows(grid.doc, q)
    state = pattern.locate([[v.text for v in r] for r in stream.grid(page)], phrase)
    first = model.net.locate(
        torch.from_numpy(state.features)[None],
        torch.ones((1, len(state.features)), dtype=torch.bool),
    )
    k, _ = selector.choice(first)
    keys = dict(zip([None, *state.indexes], first[0].tolist(), strict=True))
    if not k:
        return keys, None, None
    option = pattern.compare(state, k - 1)
    latter = model.net.lookup(
        torch.tensor([option.question]),
        torch.tensor([option.headings]),
        torch.from_numpy(option.features)[None],
        torch.ones((1, len(option.columns)), dtype=torch.bool),
    )
    return (
        keys,
        state.indexes[k - 1],
        dict(zip(option.columns, latter[0].tolist(), strict=True)),
    )


def moved(z, height, width):
    if z is None:
        return None
    return (height - z[0] if z[0] else 0, width - 1 - z[1])


def compare(model, before, after, q, first, second):
    h, w = len(before.rows), len(before.rows[0])

    def rename(slot):
        return moved(slot, h, w)

    a, k, p = weights(model, before, q)
    b, j, r = weights(model, after, q)
    row = proof(a, b, rename)
    column = (
        proof(p, r, lambda t: w - 1 - t)
        if p is not None and r is not None and rename(k) == j
        else None
    )
    old = first.report["table"]
    new = second.report["table"]
    same = rename(old["index"]) == new["index"] and new["decision"] == old["decision"]
    if first.reply and second.reply:
        same = same and first.reply.eqr == second.reply.eqr
    certified = row["certified"] and (
        (k is None and j is None) or bool(column and column["certified"])
    )
    if certified:
        assert same
    return dict(key=row, field=column, certified=certified, same=same)


def interventions(input_table):
    base = input_table.doc.text.split("\n")
    head = base[0].split("\t")
    left, right = (s.CELLS.index(k) for k in grade.PHONE)
    assert len(head) == len(s.CELLS) and head[left] != head[right]
    swap = head[:]
    swap[left], swap[right] = head[right], head[left]
    hide = swap[:]
    hide[left] = hide[right] = "·"

    def render(x):
        return stream.obtain(None, "\n".join(["\t".join(x), *base[1:]]))

    return render(swap), render(hide)


def credited(out, target):
    """Both the address and value follow the selected heading's physical column."""
    return int(
        out.reply is not None
        and out.report["table"]["index"] == tuple(target["field"])
        and grade.good(out.reply.text, target["label"], target["role"])
    )


def signature(out):
    return (
        port.stamp(out.reply.eqr) if out.reply else None,
        tuple(out.report.get("bounds") or []),
        out.report.get("status"),
        out.report["table"]["decision"],
    )


def main(pin):
    t, b, the_grade = s.begin(
        "labels",
        [
            s.R / "labels.py",
            c.check(s.A / "column-test.md", REG),
            s.path("kernel"),
            "research/formal/TableReading.lean",
            s.R / "grade.py",
            s.R / "freeze.py",
            s.R / "jobs.py",
            s.E / "desk.py",
            s.E / "selector.py",
            s.E / "identity.py",
        ],
        "grade",
        pin,
    )
    frozen = s.read("freeze", the_grade["freeze"])
    s.read("jobs", freeze.JOBS)
    run = s.read("table", frozen["modes"]["table"])
    fit = s.read("fit", run["fit"])
    torch.set_num_threads(1)
    model = selector.Binding.load(expected=fit["model"])
    data = s.lines("table.jsonl.gz", run)
    truths = grade.anatomy()
    frames = {(m["view"], m["id"]): m for m in data}
    counts = defaultdict(Counter)
    comparisons = []
    responses = []
    swapped = defaultdict(Counter)
    pairs = defaultdict(dict)
    with ZipFile(s.W / "table.zip") as z:

        @lru_cache(maxsize=24)
        def value(k):
            raw = z.read(k + ".eqr")
            assert c.digest(raw) == k
            return raw

        @lru_cache(maxsize=6)
        def grid(k):
            return stream.obtain(None, value(k))

        @lru_cache(maxsize=2)
        def assigned(k):
            return interventions(grid(k))

        def replay(item):
            h = item["streams"]
            whole = grid(h["input"])
            q = stream.question(None, value(h["question"]))
            out = desk.answer(whole, q, model)
            old = item["trace"]
            matches = signature(out) == (
                h.get("answer"),
                tuple(old.get("bounds") or []),
                old["status"],
                old["table"]["decision"],
            )
            return matches, whole, q, out

        for k, row in truths.items():
            name = row["dataset"]
            count = counts[name]
            item = frames["picture", k]
            count["asked"] += 1
            if "error" not in item:
                count["available"] += 1
                count["paired"] += int(replay(item)[0])
            if name == "wiki":
                continue
            direct, turned = frames["typed", k], frames["permuted", k]
            if "error" in direct or "error" in turned:
                count["unreadable"] += 1
                continue
            hit, original, q, current = replay(direct)
            ok, translated, tq, changed = replay(turned)
            assert hit and ok and q.eqr == tq.eqr
            cert = compare(model, original, translated, q, current, changed)
            comparisons.append(dict(id=k, **cert))
            count["checked"] += 1
            count["same"] += int(cert["same"])
            count["certified"] += int(cert["certified"])
            if row["role"] not in grade.PHONE:
                continue
            other = "local" if row["role"] == "office" else "office"
            reference = next(
                v
                for v in truths.values()
                if v["origin"] == row["origin"]
                and v["row"] == row["row"]
                and v["role"] == other
            )
            if not (
                row["different"]
                and grade.digits(row["label"])
                and grade.digits(reference["label"])
            ):
                continue
            switch, blind = assigned(direct["streams"]["input"])
            targets = (row, reference)
            calls = [
                current,
                desk.answer(switch, q, model),
                desk.answer(blind, q, model),
            ]

            tallies = Counter(total=1)
            for action, out, target in zip(
                ("intact", "changed", "hidden_a", "hidden_b"),
                (*calls, calls[2]),
                (*targets, *targets),
                strict=True,
            ):
                tallies[action] = credited(out, target)
            tallies["follow"] = tallies["intact"] * tallies["changed"]
            tallies["hidden"] = tallies["hidden_a"] + tallies["hidden_b"]
            assert tallies["hidden"] <= 1
            swapped[name].update(tallies)
            pairs[name, row["unit"], row["row"]][row["role"]] = tallies
            responses.append(
                dict(id=k, signatures=[signature(a) for a in calls], counts=tallies)
            )
        assert all(set(v) == set(grade.PHONE) for v in pairs.values())
        for (lang, _, _), two in pairs.items():
            out = swapped[lang]
            out["venues"] += 1
            for op in ("intact", "changed", "follow"):
                out["both_" + op] += int(all(t[op] for t in two.values()))
    files = {
        name: c.rows(s.W / name, docs)
        for name, docs in (
            ("heading-responses.jsonl.gz", responses),
            ("score-errors.jsonl.gz", comparisons),
        )
    }
    measurements = {}
    for term in ("key", "field"):
        r = [x[term] for x in comparisons if x[term] is not None]
        measurements[term] = dict(
            total=len(r),
            min_gap=min(v["gap"] for v in r),
            max_drift=max(v["drift"] for v in r),
            ties=sum(x["tie"] for x in r),
            certified=sum(x["certified"] for x in r),
        )
    print(counts, swapped, measurements, flush=True)
    s.finish(
        "labels",
        t,
        b,
        files,
        grade=pin,
        counts=counts,
        labels=swapped,
        bounds=measurements,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
