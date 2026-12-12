"""Recount names and hit preservation for all proposed print label strategies."""

from __future__ import annotations
import argparse
from collections import Counter
from statistics import median
import time

import numpy as np

from radial.stream_folio import Glyph
from radial.stream_routing import orient
from radial.stream_agreement import project
from research.review_stream_agreement import labels
from research.grade_stream_print_label import distance
from research.grade_stream_caption import truth, SOURCE, ANNOTATIONS, references, SUBJECTS, labeled, PIN
from research.train_stream_agreement import REG
from research.train_stream_plates import match
from research.emit_stream_agreement import (
    ANSWERS,
    FREEZE,
    PARTS,
    P,
    D,
    rows,
    provenance,
    sha,
    read,
    write,
    expense,
    acquire,
    sample,
)

ARMS = ("old", "open", "combined", "final")
RESULT = P / "result.json"
LEDGER = D / "grades.json"
SEED = 418765


def verify(pin):
    if not pin or sha(FREEZE) != pin:
        raise ValueError("Missing prediction pin")
    doc = read(FREEZE)
    card, checks = provenance(doc["fit"])
    if doc["bindings"] != checks or sha(ANSWERS) != doc["answers"]:
        raise ValueError("Answers changed")
    profile = card["choice"]["threshold"]
    data = read(ANSWERS)
    assert tuple(data) == PARTS
    for key in PARTS:
        for s, pred in zip(rows(key), data[key], strict=True):
            assert (s["id"], s["png"]) == (pred["id"], pred["png"])
            scan = orient(acquire(s), pred["vote"]["turns"])

            def confirm(record):
                if record is not None:
                    cell = Glyph.from_image(scan.crop(record["box"]), box=record["box"])
                    assert sample(cell) == record

            for box, item in zip(pred["stream"], pred["items"], strict=True):
                confirm(box)
                assert box["box"] == item["box"]
            used = set()
            for q in pred["replies"]:
                assert q["index"] not in used and 0 <= q["index"] < len(pred["items"])
                used.add(q["index"])
                assert project(q["old"], q["open"], q["probability"], q["stable"], profile) == (
                    q["final"],
                    q["route"],
                )
                assert 0 <= q["probability"] <= 1
                confirm(q["evidence"])
                for a in q["letters"]:
                    confirm(a)
    return data


def actual(part):
    if part == "further":
        yield from labels(REG)
    else:
        roster = list(labeled(part, PIN))
        records = (
            references(part, SUBJECTS)
            if part == "test"
            else list(truth(SOURCE, ANNOTATIONS)[1].values())
        )
        for (r, z), title in zip(roster, records, strict=True):
            yield r, title, z


def assess(source, names, marks, pred, known):
    assert source["id"] == pred["id"] and source["png"] == pred["png"]
    normal = pred["vote"]["turns"] == 0
    mapped = {}
    if normal and pred["items"]:
        mapped = {i: j for i, j, m in match([v[0] for v in marks], [v["box"] for v in pred["items"]])}
    by_id = {q["index"]: q for q in pred["replies"]}
    table = []
    for i, (bbox, value) in enumerate(marks):
        j = mapped.get(i)
        item = by_id.pop(j, {})
        table.append(
            dict(
                truth=value, box=bbox, position=j, seen=value in known, **{k: item.get(k) for k in ARMS}
            )
        )
    for j, left in by_id.items():
        table.append(dict(truth=None, box=None, position=j, seen=False, **{k: left[k] for k in ARMS}))
    perf = {}
    for k in ARMS:
        hits = sum(r["truth"] == r[k] and bool(r[k]) for r in table)
        errors = sum(bool(r[k]) and r[k] != r["truth"] for r in table)
        perf[k] = dict(
            hit=hits,
            wrong=errors,
            exact=int(hits == len(marks) and not errors),
            kept=sum(bool(r["truth"]) and r["truth"] == r["old"] == r[k] for r in table),
            no_fit_hits=sum(bool(r["truth"]) and not r["seen"] and r["truth"] == r[k] for r in table),
            changes=sum(distance(r["truth"] or "", r[k] or "") for r in table),
        )
    title = pred["names"][0]["spelling"] if pred["names"] else None
    return dict(
        id=source["id"],
        names=names,
        title=title,
        stats=dict(
            pages=1,
            original=len(marks),
            title=int(bool(title and title in names)),
            primary=int(title == names[:1]),
            oriented=int(normal and pred["vote"]["accepted"]),
            pairs=len(mapped),
            returned=len(pred["items"]),
            position=len(pred["replies"]),
            characters=sum(len(s) for _, s in marks),
            letters=sum(len(v["letters"]) for v in pred["replies"]),
            unseen=sum(s not in known for _, s in marks),
        ),
        metrics=perf,
        table=table,
        seconds=pred["seconds"],
    )


def merge(records):
    result = {}
    stats = sum((Counter(q["stats"]) for q in records), Counter())
    n = len(records)
    draws = np.random.default_rng(SEED).integers(n, size=(10000, n))
    for k in ARMS:
        out = {tag: sum(v["metrics"][k][tag] for v in records) for tag in records[0]["metrics"][k]}
        out["precision"] = out["hit"] / max(1, out["hit"] + out["wrong"])
        out["recall"] = out["hit"] / stats["original"]
        if k != "final":
            for tag in ("hit", "wrong"):
                changes = np.array([v["metrics"]["final"][tag] - v["metrics"][k][tag] for v in records])
                out["delta_" + tag] = dict(
                    mean=float(changes.mean()),
                    limits=np.quantile(changes[draws].mean(1), [0.025, 0.975]).tolist(),
                    positive=int((changes > 0).sum()),
                    negative=int((changes < 0).sum()),
                )
        result[k] = out
    return dict(source=stats, arms=result, milliseconds=median(z["seconds"] for z in records) * 1e3)


def main(pin):
    if LEDGER.exists() or RESULT.exists():
        raise FileExistsError(RESULT)
    t, c = time.perf_counter(), time.process_time()
    data = verify(pin)
    known = set(word for r, p in labeled("fit", PIN) for rect, word in p if "□" not in word)
    results = {}
    all_rows = {}
    for k, group in data.items():
        examples = [
            assess(r, label, marks, q, known)
            for (r, label, marks), q in zip(actual(k), group, strict=True)
        ]
        results[k] = merge(examples)
        all_rows[k] = examples
        print(k, [results[k]["arms"][a]["hit"] for a in ARMS])
    write(LEDGER, all_rows)
    before = merge(all_rows["test"] + all_rows["new"])["arms"]
    assert (
        before["old"]["hit"] == 361 and before["old"]["wrong"] == 3 and before["combined"]["hit"] == 362
    )
    candidate = before["final"]
    recent = results["further"]["arms"]
    previous = candidate["kept"] >= 360 and candidate["wrong"] < 3
    ok = (
        recent["final"]["recall"] >= 0.9
        and recent["final"]["precision"] >= 0.98
        and recent["final"]["hit"] >= recent["old"]["hit"]
        and recent["final"]["wrong"] <= recent["old"]["wrong"]
    )
    write(
        RESULT,
        dict(
            implementation=sha(__file__),
            freeze=pin,
            reference=REG,
            case_hash=sha(LEDGER),
            groups=results,
            old=candidate,
            regression=previous,
            addition=ok,
            use=previous and ok,
            cost=expense(t, c),
            seed=SEED,
        ),
    )
    print(sha(RESULT), candidate, ok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    main(parser.parse_args().pin)
