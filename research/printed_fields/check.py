"""Recount using integral rectangles and decisions from the immutable pre-key records."""

from __future__ import annotations
from collections import Counter, defaultdict
from math import isclose
import re
import sys
import numpy as np

from . import study as f, directory, wide, native, control
from .study import c

STAGE = "check"
FACES = ("normal", "other")
PRIMARY = "book_agreement"


def mark(answer):
    compact = re.sub(r"\s+", "", answer or "")
    if compact.startswith("[") and compact.endswith("]"):
        compact = compact[1:-1]
    return compact.upper() if compact.isascii() else compact


def rect(size, key, spot):
    if spot is None or key is None:
        return False, 0.0
    x, y, r, s = [int(round(a * b)) for a, b in zip(key, list(size) * 2, strict=True)]
    a, b, u, v = spot
    match = 2 * x <= a + u < 2 * r and 2 * y <= b + v < 2 * s
    width = max(0, min(r, u) - max(x, a))
    height = max(0, min(s, v) - max(y, b))
    cover = width * height
    return match, cover / ((u - a) * (v - b) + (r - x) * (s - y) - cover)


def decode(section, key, size, packets, date):
    entry = section["entry"]
    same = bool(entry and entry["sheet"] == key["page"])
    field = entry if same else {"head": None, "tag": None}
    h, x = rect(size, key["box"], field["head"])
    values = dict(
        page=same,
        head=h,
        box=x,
        both50=x >= 0.5,
        failed=entry is None,
        readback=section["reading"] == key["word"],
    )
    packet = None if not entry else packets[section["packet"]]["data"]
    if date:
        t, y = rect(size, key["tag"], field["tag"])
        aux = packet and packet["tag"]
        code = (
            ""
            if not aux
            else "".join("0123456789OE"[row.index(max(row))] for row in aux["cells"])
        )
        right = bool(code and code == key["code"])
        assert (section["stop"] == "complete") == bool(code)
        values.update(
            label=t,
            label_overlap=y,
            marked50=y >= 0.5,
            complete=bool(code),
            value=code,
            blank=not code,
            answer=right,
            wrong_page=right and not same,
            wrong_head=right and same and not h,
            grounded=right and h and t,
            positioned=h and t,
            missing=entry is not None and not aux,
        )
    else:
        values.update(complete=entry is not None)
        assert (section["stop"] == "complete") == values["complete"]
    return values


def external(record, key):
    a = record.get("call", {}).get("record", {}).get("answer", {})
    finished = a.get("stop") in ("stop", "close") and isinstance(a.get("text"), str)
    val = mark(a["text"]) if finished else ""
    return dict(
        complete=finished,
        cap=a.get("stop") == "cap",
        value=val,
        blank=not val,
        literal=finished and a["text"] == key["code"],
        answer=val == key["code"],
        code=bool(re.fullmatch(r"OE|[0-9][0-9]", val)),
        failed=not a,
    )


def validate(heard, raw, source, prior, writer, packets, request, mode, dims, tally):
    references = f.rows(source, f.FAMILIES)
    keys = {}
    for r in references:
        assert r["id"] not in keys
        keys[r["id"]] = r
    assert len(keys) == 288
    groups = defaultdict(list)
    for q, row in zip(request, heard, strict=True):
        i = q["i"]
        base = raw[i]
        target = keys[q["id"]]
        assert all(q[a] == row[a] for a in ("i", "id", "edition", "face", "task"))
        assert row["page"] == target["page"]
        assert (
            row["cluster"] == target["cluster"]
            and row["position"] == target["position"]
        )
        assert row["request_readback"] == (base["request"]["reading"] == target["word"])
        assert base["source"]["rgb"] == q["rgb"] and target["key"] == q["edition"]
        groups[(q["edition"], q["task"], q["face"], row["page"])].append(i)
    assert len(groups) == 576
    for (name, task, face, page), ids in groups.items():
        is_date = task == "date"
        size = dims[name][page - 1]
        assert len(ids) == (2 if name == "ayto" else 1)
        for slot, i in enumerate(ids):
            row = heard[i]
            assert i == row["i"]
            target = keys[row["id"]]
            if is_date:
                other = ids[1 - slot]
                assert other == row["swap"]
                reply = external(writer[i], target)
                reply["exchanged"] = external(writer[other], target)["answer"]
                assert all(row["writer"][k] == v for k, v in reply.items())
                assert row["training"] == (target["code"] == mode)
                tally["short_answers"] += 1
            else:
                for k, answer in prior[i]["responses"].items():
                    assert row["prior"][k] == dict(
                        page=page == answer["first"],
                        refused=not answer["first"],
                        top5=page in answer["top"],
                    )
                    tally["control"] += 1
            for label, result in row["methods"].items():
                scope, name_of_method = label.split("_")
                answer = raw[i]["routes"][scope]["arms"][name_of_method]
                facts = decode(answer, target, size, packets, is_date)
                if is_date:
                    match = decode(
                        raw[other]["routes"][scope]["arms"][name_of_method],
                        target,
                        size,
                        packets,
                        True,
                    )
                    agree = reply["code"] and facts["value"] == reply["value"]
                    facts.update(
                        exchanged=match["answer"],
                        exchanged_grounded=match["grounded"],
                        agreed=agree,
                        agreed_correct=agree and facts["answer"],
                    )
                assert all(result[k] == v for k, v in facts.items())
                tally["visual"] += 1
    return groups


def check_gap(n, delta, record, tally):
    assert len(delta) == n
    # Same deterministic draws. Dot product over the multiplicity of each
    # cluster, with two questions always sampled together.
    index = np.random.default_rng(512129).integers(0, n, size=n * 10000)
    weights = np.bincount(
        index + np.repeat(np.arange(10000) * n, n), minlength=n * 10000
    ).reshape(10000, n)
    lo, hi = np.percentile(weights @ delta / n, [2.5, 97.5])
    assert record["gains"] == int((delta > 0).sum()) and record["losses"] == int(
        (delta < 0).sum()
    )
    assert isclose(np.mean(delta), record["difference"], abs_tol=1e-15)
    assert isclose(float(lo), record["lower"], abs_tol=1e-15)
    assert isclose(float(hi), record["upper"], abs_tol=1e-15)
    tally["intervals"] += 1


def recount(panel, rows, indices, date, tally):
    ids = np.array(indices, int)
    assert len(ids) == panel["pages"] and ids.size == panel["n"]

    def item(i, law, signal):
        row = rows[i]
        if law == "training":
            return row["training"]
        if law == "writer":
            return row["writer"][signal]
        return {**row.get("prior", {}), **row["methods"]}[law][signal]

    def table(law, signal):
        return np.array([item(j, law, signal) for j in ids.flat], float).reshape(
            ids.shape
        )

    assert sum(rows[j]["request_readback"] for j in ids.flat) == panel["read_query"]
    for law, entries in panel["counts"].items():
        for stat, want in entries.items():
            if stat.endswith("_mean"):
                assert np.isclose(
                    table(law, stat[:-5]).mean(), want, rtol=0, atol=1e-14
                )
            elif stat in ("on_page_correct", "on_head_correct"):
                assert (
                    sum(
                        table(law, stat.split("_")[1]).ravel()
                        * table(law, "answer").ravel()
                    )
                    == want
                )
            else:
                assert table(law, stat).sum() == want
            tally["totals"] += 1
    if date:
        for key, expected in panel["writer"].items():
            assert isclose(table("writer", key).sum(), expected, abs_tol=1e-12)
        assert panel["training"] == table("training", "answer").sum()
        for law, criteria in panel["pairs"].items():
            for key, amount in criteria.items():
                assert table(law, key).prod(axis=1).sum() == amount
                tally["pairs"] += 1
    else:
        for law, entries in panel["previous"].items():
            for key, want in entries.items():
                assert table(law, key).sum() == want
    for label, measures in (
        ("gain", panel["gain"]),
        ("pointing_gain", panel["pointing_gain"]),
    ):
        for key, rec in measures.items():
            if date:
                k = "answer" if label == "gain" else "grounded"
                a = "given_agreement" if key == "writer_within_page" else PRIMARY
                b = (
                    "writer"
                    if key == "writer_within_page"
                    else PRIMARY
                    if key == "exchanged"
                    else key
                )
                diff = table(a, k).prod(axis=1) - table(
                    b, "exchanged" if key == "exchanged" else k
                ).prod(axis=1)
            else:
                k = "page" if label == "gain" else "head"
                a = "given_agreement" if key.startswith("given_") else PRIMARY
                diff = (table(a, k) - table(key, k)).mean(axis=1)
            check_gap(len(indices), diff, rec, tally)


def main(pin):
    t, bind = f.begin(
        STAGE,
        f.R / "check.py",
        f.R / "grade.py",
        f.path("result"),
        f.path("seal"),
        f.path("native"),
        f.path("lookup"),
        f.path("wide"),
        f.path("sources"),
        *directory.FILES,
    )
    result = f.get("result", pin)
    link = f.get("seal", result["seal"])
    assert link["sources"] == result["sources"]
    components = [
        f.get(stage, link[stage])
        for stage in ("native", "lookup", "wide", "sources", "directory")
    ]
    prior, controls, writer, source, release = components
    assert all(
        r["sources"] == result["sources"] for r in (prior, controls, writer, release)
    )
    for r in (prior, controls, writer):
        for name in r["files"]:
            f.private(r, name)
    dimensions = {}
    for key in f.NAMES:
        repo = directory.load(link["directory"], key, result["sources"])
        dimensions[key] = [p["size"] for p in repo.details]
        del repo
    counts = Counter(x["code"] for x in f.rows(source, f.TRAIN) if x["code"])
    mode = sorted(counts, key=lambda k: (-counts[k], k))[0]
    assert counts[mode] == result["mode"]["frequency"]
    src = f.rows(source, f.INPUTS)
    records = f.rows(result, "grades.gz")
    raw = f.rows(prior, native.OUTPUTS)
    assert len(records) == len(src) == len(raw) == 832
    old = {r["i"]: r for r in f.rows(controls, control.ROWS)}
    wide_rows = {r["query"]["i"]: r for r in f.rows(writer, wide.DATA)}
    packet = c.read(f.W / native.FILES, prior["files"][native.FILES])
    tally = Counter()
    groups = validate(
        records, raw, source, old, wide_rows, packet, src, mode, dimensions, tally
    )
    for book in f.NAMES:
        for task in ("entry", "date") if book == "ayto" else ("entry",):
            for face in FACES:
                subset = sorted(
                    (g for key, g in groups.items() if key[:3] == (book, task, face)),
                    key=lambda ids: records[ids[0]]["cluster"],
                )
                p = (
                    result["dates"][face]
                    if task == "date"
                    else result["entries"][book][face]
                )
                recount(p, records, subset, task == "date", tally)
    decisions = result["decision"]
    for book in f.NAMES:
        entry = result["entries"][book]["normal"]
        positive = (
            entry["counts"][PRIMARY]["head"] > entry["n"] / 2
            and entry["gain"]["chain"]["lower"] > 0
        )
        assert decisions["entry"][book] == positive
    dates = result["dates"]
    a = dates["normal"]
    lower = {k: r["lower"] > 0 for k, r in a["gain"].items()}
    assert decisions["date"] == (
        a["pairs"][PRIMARY]["grounded"] >= 33
        and dates["other"]["counts"][PRIMARY]["grounded"] >= 65
        and lower["training"]
        and lower["exchanged"]
    )
    assert decisions["versus_writer"] == lower["writer"]
    assert (
        decisions["over_edit"] == lower["book_edit"]
        and decisions["over_fixed"] == lower["book_fixed"]
    )
    assert (tally["visual"], tally["control"], tally["short_answers"]) == (
        4992,
        2880,
        256,
    )
    f.publish(
        STAGE,
        t,
        bind,
        checked=True,
        counts=dict(tally),
        decision=decisions,
        result=pin,
        seal=result["seal"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
