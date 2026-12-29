"""Open the answer key after all candidate selections and literal writes are fixed."""

from __future__ import annotations
from collections import Counter, defaultdict
from itertools import groupby
import re
import sys
import numpy as np

from . import study as f, native, directory, control, seal, wide
from .study import c

STAGE = "result"
TABLE = "grades.gz"
PRIMARY = "book_agreement"
MODES = tuple(k + "_" + m for k in native.SCOPES for m in seal.METHODS)
FACES = ("normal", "other")
CODES = re.compile(r"(?:OE|[0-9]{2})")


def normalize(x):
    """Drop white space and one surrounding pair of printed brackets."""
    if not isinstance(x, str) or not x:
        return ""
    x = "".join(x.split())
    if x[:1] == "[" and x[-1:] == "]":
        x = x[1:-1]
    return x.upper() if x.isascii() else x


def area(a):
    return max(0, a[2] - a[0]) * max(0, a[3] - a[1])


def locate(box, projection, size):
    # Compare in the coordinate system of the actual application raster.
    if box is None or projection is None:
        return False, 0.0
    actual = tuple(round(p * size[i % 2]) for i, p in enumerate(projection))
    assert area(actual) > 0 and area(box) > 0
    x, y = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    correct = actual[0] <= x < actual[2] and actual[1] <= y < actual[3]
    joint = area(
        (
            max(actual[0], box[0]),
            max(actual[1], box[1]),
            min(actual[2], box[2]),
            min(actual[3], box[3]),
        )
    )
    return correct, joint / (area(box) + area(actual) - joint)


def native_stats(issued, key, size, date):
    entry = issued["entry"]
    page = entry is not None and entry["sheet"] == key["page"]
    heading, box = locate(entry["head"] if page else None, key["box"], size)
    complete = issued["stop"] == "complete"
    base = dict(
        page=page,
        head=heading,
        box=box,
        both50=box >= 0.5,
        readback=issued["reading"] == key["word"],
        complete=complete,
        failed=issued["status"] == "no_match",
        status=issued["status"],
    )
    if date:
        label, mark = locate(entry["tag"] if page else None, key["tag"], size)
        value = normalize(issued.get("value")) if complete else ""
        answer = bool(value and value == key["code"])
        base.update(
            value=value,
            blank=not value,
            answer=answer,
            label=label,
            label_overlap=mark,
            wrong_page=answer and not page,
            wrong_head=answer and page and not heading,
            positioned=heading and label,
            marked50=mark >= 0.5,
            grounded=bool(heading and label and answer),
            missing=issued["status"] == "no_label",
        )
    return base


def wide_stats(item, key):
    ok = item["status"] == "recorded"
    a = item["call"]["record"]["answer"] if ok else {}
    value = normalize(a.get("text")) if a.get("valid") else ""
    return dict(
        value=value,
        answer=bool(value and value == key["code"]),
        complete=bool(a.get("valid")),
        code=bool(CODES.fullmatch(value)),
        failed=not ok,
        cap=a.get("stop") == "cap",
        blank=not value,
        literal=bool(a.get("valid") and a.get("text") == key["code"]),
        seconds=item["seconds"],
    )


def make_rows(issued, lookup, written, index, src):
    train = f.rows(src, f.TRAIN)
    refs = f.rows(src, f.FAMILIES)
    codes = Counter(r["code"] for r in train if r["code"] is not None)
    mode = min(codes, key=lambda x: (-codes[x], x))
    assert len(refs) == 288 and len(train) == 4510 and sum(codes.values()) == 1562
    assert not {r["word"] for r in refs} & {r["word"] for r in train}
    assert not {(r["key"], r["page"]) for r in refs} & {
        (r["key"], r["page"]) for r in train
    }
    tasks = list(native.queries(src, index))
    main = f.rows(issued, native.OUTPUTS)
    cont = iter(f.rows(lookup, control.ROWS))
    prior = iter(f.rows(written, wide.DATA))
    packets = c.read(f.W / native.FILES, issued["files"][native.FILES])
    dimensions = {}
    for key in f.NAMES:
        volume = directory.load(issued["directory"], key, issued["sources"])
        dimensions[key] = [p["size"] for p in volume.details]
        del volume
    records = []
    for q, z in zip(tasks, main, strict=True):
        r = refs[q["id"]]
        assert q == z["source"] and q["supplied"] == r["page"]
        assert r["id"] == q["id"] and r["key"] == q["edition"]
        date = q["task"] == "date"
        n = r["page"]
        size = dimensions[r["key"]][n - 1]
        stats = {}
        milliseconds = {}
        for scope in native.SCOPES:
            route = z["routes"][scope]
            for arm in seal.METHODS:
                item = route["arms"][arm]
                stats[scope + "_" + arm] = native_stats(item, r, size, date)
            pack = route["arms"]["agreement"]["packet"]
            milliseconds[scope] = 1000.0 * (
                z["view_s"]
                + route["selection_s"]
                + (packets[pack]["seconds"] if pack is not None else 0.0)
            )
        row = dict(
            i=q["i"],
            id=r["id"],
            cluster=r["cluster"],
            position=r["position"],
            edition=r["key"],
            face=q["face"],
            task=q["task"],
            page=n,
            methods=stats,
            request_readback=z["request"]["reading"] == r["word"],
            timings=milliseconds,
        )
        if date:
            old = next(prior)
            assert old["query"] == q and CODES.fullmatch(r["code"])
            row["writer"] = wide_stats(old, r)
            row["training"] = mode == r["code"]
        else:
            old = next(cont)
            assert old["i"] == q["i"] and old["id"] == r["id"]
            row["prior"] = {
                k: dict(
                    page=v["first"] == n, top5=n in v["top"], refused=v["first"] is None
                )
                for k, v in old["responses"].items()
            }
        records.append(row)
    assert next(cont, None) is next(prior, None) is None
    for face in FACES:
        addresses = defaultdict(list)
        for row in records:
            if row["face"] == face and row["task"] == "date":
                addresses[row["page"]].append(row)
        assert len(addresses) == 64
        for a, b in addresses.values():
            assert a["cluster"] == b["cluster"] and (a["position"], b["position"]) == (
                0,
                1,
            )
            assert refs[a["id"]]["code"] != refs[b["id"]]["code"]
            for u, v in ((a, b), (b, a)):
                goal = refs[u["id"]]["code"]
                u["swap"] = v["i"]
                u["writer"]["exchanged"] = v["writer"]["value"] == goal
                for name in MODES:
                    w = u["methods"][name]
                    p = v["methods"][name]
                    w["exchanged"] = p["value"] == goal
                    other = main[v["i"]]["routes"]
                    scope, method = name.split("_")
                    check = native_stats(
                        other[scope]["arms"][method],
                        refs[u["id"]],
                        dimensions["ayto"][u["page"] - 1],
                        True,
                    )
                    assert check["answer"] == w["exchanged"]
                    w["exchanged_grounded"] = check["grounded"]
                    w["agreed"] = bool(
                        CODES.fullmatch(w["value"])
                        and w["value"] == u["writer"]["value"]
                    )
                    w["agreed_correct"] = w["agreed"] and w["answer"]
    return records, dict(
        training_examples=sum(codes.values()),
        frequency=codes[mode],
        tied=len([i for i in codes.values() if i == codes[mode]]),
    )


def paired(a, b, draws):
    x, y = np.asarray(a, float), np.asarray(b, float)
    assert x.shape == y.shape == (draws.shape[1],)
    deltas = x - y
    lo, hi = np.quantile(deltas[draws].mean(1), (0.025, 0.975))
    return dict(
        difference=float(deltas.mean()),
        lower=float(lo),
        upper=float(hi),
        gains=int(np.sum(deltas > 0)),
        losses=int(np.sum(deltas < 0)),
    )


def summary(block, dates):
    views = [r["methods"] for r in block]
    table = {}
    for name in MODES:
        cells = [r[name] for r in views]
        table[name] = {
            k: sum(row[k] for row in cells)
            for k, v in cells[0].items()
            if isinstance(v, bool)
        }
        for label in ("box", "label_overlap") if dates else ("box",):
            table[name][label + "_mean"] = float(np.mean([u[label] for u in cells]))
        if dates:
            table[name]["on_page_correct"] = sum(
                row["page"] and row["answer"] for row in cells
            )
            table[name]["on_head_correct"] = sum(
                row["head"] and row["answer"] for row in cells
            )
    data = dict(
        n=len(block), counts=table, read_query=sum(r["request_readback"] for r in block)
    )
    times = {}
    for k in native.SCOPES:
        x = np.array([r["timings"][k] for r in block])
        times[k] = dict(
            mean_ms=float(x.mean()),
            median_ms=float(np.median(x)),
            p95_ms=float(np.percentile(x, 95)),
        )
    data["components"] = times
    return data


def panels(rows, edition, task, face):
    items = [
        r
        for r in rows
        if r["edition"] == edition and r["task"] == task and r["face"] == face
    ]
    clusters = [list(g) for _, g in groupby(items, key=lambda r: r["cluster"])]
    assert [g[0]["cluster"] for g in clusters] == list(range(len(clusters)))
    assert len({g[0]["page"] for g in clusters}) == len(clusters)
    assert all(len(g) == (2 if edition == "ayto" else 1) for g in clusters)
    return items, clusters


def samples(n):
    return np.random.Generator(np.random.PCG64(f.SEED)).integers(n, size=(10000, n))


def entry(rows, edition, face):
    items, groups = panels(rows, edition, "entry", face)
    sheet = summary(items, False)
    draws = samples(len(groups))

    def page_score(method, field):
        def credit(z):
            return (z["methods"] if method in MODES else z["prior"])[method][field]

        return [np.mean([credit(v) for v in g]) for g in groups]

    prior = {
        k: {
            m: sum(r["prior"][k][m] for r in items) for m in ("page", "top5", "refused")
        }
        for k in control.NAMES
    }
    differences = {}
    for key in (*control.NAMES, "book_fixed", "book_edit"):
        differences[key] = paired(
            page_score(PRIMARY, "page"), page_score(key, "page"), draws
        )
    gaps = {
        scope + "_" + name: paired(
            page_score(scope + "_agreement", "head"),
            page_score(scope + "_" + name, "head"),
            draws,
        )
        for scope in native.SCOPES
        for name in ("edit", "fixed")
    }
    return dict(
        **sheet, pages=len(groups), previous=prior, gain=differences, pointing_gain=gaps
    )


def dates(rows, face):
    items, groups = panels(rows, "ayto", "date", face)
    sheet = summary(items, True)
    choices = (*MODES, "writer", "training")

    def mark(row, method, attr):
        if method == "training":
            assert attr == "answer"
            return row["training"]
        if method == "writer":
            return row["writer"][attr]
        return row["methods"][method][attr]

    def paired_ok(method, attr):
        return [all(mark(v, method, attr) for v in g) for g in groups]

    pairs = {}
    for key in choices:
        fields = ("answer",)
        if key != "training":
            fields += ("exchanged",)
        if key in MODES:
            fields += (
                "page",
                "head",
                "label",
                "positioned",
                "grounded",
                "exchanged_grounded",
            )
        pairs[key] = {attr: sum(paired_ok(key, attr)) for attr in fields}
    draws = samples(len(groups))
    high = paired_ok(PRIMARY, "answer")
    comparisons = {
        k: paired(high, paired_ok(k, "answer"), draws) for k in choices if k != PRIMARY
    }
    comparisons["exchanged"] = paired(high, paired_ok(PRIMARY, "exchanged"), draws)
    indiv = {
        m: sum(r["writer"][m] for r in items)
        for m in items[0]["writer"]
        if isinstance(items[0]["writer"][m], bool)
    }
    indiv["seconds"] = sum(r["writer"]["seconds"] for r in items)
    comparisons["writer_within_page"] = paired(
        paired_ok("given_agreement", "answer"), paired_ok("writer", "answer"), draws
    )
    points = {
        m: paired(paired_ok(PRIMARY, "grounded"), paired_ok(m, "grounded"), draws)
        for m in MODES
        if m != PRIMARY
    }
    return dict(
        **sheet,
        pages=len(groups),
        pairs=pairs,
        gain=comparisons,
        pointing_gain=points,
        writer=indiv,
        training=sum(r["training"] for r in items),
    )


def decide(index, dates):
    def word(x):
        return (
            2 * x["counts"][PRIMARY]["head"] > x["n"]
            and x["gain"]["chain"]["lower"] > 0
        )

    normal, other = dates["normal"], dates["other"]
    a = normal["pairs"][PRIMARY]["grounded"] * 2 > normal["pages"]
    b = other["counts"][PRIMARY]["grounded"] * 2 > other["n"]
    lower = {k: v["lower"] > 0 for k, v in normal["gain"].items()}
    mode, exchange = lower["training"], lower["exchanged"]
    return dict(
        entry={k: word(r["normal"]) for k, r in index.items()},
        date=bool(a and b and mode and exchange),
        versus_writer=lower["writer"],
        date_conditions=dict(
            normal_pair=a, other_questions=b, training=mode, exchanged=exchange
        ),
        over_edit=lower["book_edit"],
        over_fixed=lower["book_fixed"],
    )


def main(pin):
    t, bind = f.begin(
        STAGE,
        f.path("seal"),
        f.R / "seal.py",
        f.R / "grade.py",
        f.path("sources"),
        f.path("directory"),
        f.path("native"),
        f.path("lookup"),
        f.path("wide"),
        *directory.FILES,
    )
    registration = f.get("seal", pin)
    assert registration["checked"]["primary"]["decisions"] == 4992
    statuses = seal.load(
        registration["native"], registration["lookup"], registration["wide"]
    )
    assert (
        statuses[0]["sources"] == registration["sources"]
        and statuses[0]["directory"] == registration["directory"]
    )
    rows, baseline = make_rows(*statuses)
    entries = {k: {face: entry(rows, k, face) for face in FACES} for k in f.NAMES}
    answer = {face: dates(rows, face) for face in FACES}
    decision = decide(entries, answer)
    assert len(rows) == 832
    files = {TABLE: c.rows(f.W / TABLE, rows)}
    f.publish(
        STAGE,
        t,
        bind,
        seal=pin,
        sources=registration["sources"],
        entries=entries,
        dates=answer,
        mode=baseline,
        decision=decision,
        files=files,
        seed=f.SEED,
        replicates=10000,
    )
    print("comparison", decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
