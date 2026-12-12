"""Post-freeze page-level, ink-level and subject-level routing grades."""

from __future__ import annotations
from collections import Counter
from zipfile import ZipFile
import argparse
import hashlib
import os
import time

import cv2
import numpy as np

from radial.stream_folio import Folio
from radial.stream_routing import orient
from research.emit_stream_routing import (
    SECTIONS,
    FREEZE,
    SOURCE,
    DECISIONS,
    OUTPUT,
    PIXELS,
    OUT,
    DIR,
    sha,
    read,
    write,
    bindings,
    acquire,
    roster,
    ARM_NAMES,
)
from research.review_stream_routing import truth
from research.train_stream_routing import ANNOTATIONS
from research.review_stream_plates import marked_sources
from research.train_stream_plates import aggregate, GOLD, page
from research.grade_stream_plates import check, scale, bootstrap
from research.grade_stream_column import hits, exact, recount
from research.stream_column_subjects import references
from research.train_stream_column import SUBJECTS

PREVIOUS_COLUMNS = "d4865da6687a90bf07f70e0993ce8961394e08607a72cd4bed854f892b0466d2"
RESULT = OUT / "result.json"
CASES = DIR / "grades.json"


def box(box, size, turns):
    a, b, c, d = box
    w, h = size
    for _ in range(turns):
        a, b, c, d = w - d, a, w - b, c
        w, h = h, w
    return [a, b, c, d]


def confirm(pin):
    if not pin or sha(FREEZE) != pin:
        raise ValueError("Supply external freeze hash")
    seal = read(FREEZE)
    if bindings(seal["fit"]) != seal["bindings"] or seal["source"] != SOURCE:
        raise ValueError("Changed release")
    if sha(PIXELS) != seal["pixels"] or sha(OUTPUT) != seal["replies"]:
        raise ValueError("Missing or incomplete outputs")
    inputs = {s: roster(s, SOURCE) for s in SECTIONS}
    answers = read(OUTPUT)
    assert tuple(answers) == SECTIONS and seal["parts"] == {k: len(a) for k, a in inputs.items()}
    numbers = Counter()
    with ZipFile(PIXELS) as z:
        keys = set()
        for part, rows in inputs.items():
            for a, q in zip(rows, answers[part], strict=True):
                assert a["id"] == q["id"] and a["size"] == q["size"] and a["png"] == q["png"]
                vote = q["vote"]
                assert q["active"] == (vote["accepted"] and len(q["items"]) >= 2)
                assert 0 <= vote["turns"] < 4
                chosen = q["items"] if q["active"] else []
                q["regions"] = [{**t, "box": box(t["box"], a["size"], vote["turns"])} for t in chosen]
                members = [z.read(h + ".png") for h in q["frames"]]
                keys.update(q["frames"])
                assert [hashlib.sha256(data).hexdigest() for data in members] == q["frames"]
                recovered = Folio.join(members) if members else Folio(())
                assert recovered.fingerprint == q["reply"] and len(recovered) == len(chosen)
                assert list(q["readings"]) == list(ARM_NAMES)
                for arm, ranking in q["readings"].items():
                    assert len(ranking) == (
                        5 if q["single"] and (arm != "early" or len(chosen) > 3) else 0
                    )
                if len(chosen):
                    image = acquire(a)
                    upright = orient(image, vote["turns"])
                    for rec, orig, cell in zip(chosen, q["regions"], recovered.cells, strict=True):
                        assert not cell.text and not cell.suggested
                        assert cell.rgba == upright.crop(rec["box"]).convert("RGBA").tobytes()
                        assert (
                            cell.rgba
                            == orient(image.crop(orig["box"]), vote["turns"]).convert("RGBA").tobytes()
                        )
                numbers[part] += len(chosen)
        assert len(z.namelist()) == len(keys) == seal["frames"]
    return inputs, answers, numbers


def results(records):
    count = len(records)
    return dict(
        pages=count,
        raw=sum(len(r["baseline"]) >= 2 for r in records),
        triggers=sum(r["vote"]["accepted"] for r in records),
        active=sum(r["active"] for r in records),
        known_turn=sum(r["active"] and r["vote"]["turns"] == 0 for r in records),
        marks=sum(len(r["regions"]) for r in records),
        column=sum(r["single"] for r in records),
        median=float(np.median([r["elapsed"] for r in records])),
        total=sum(r["elapsed"] for r in records),
        bare=sum(r["source_seconds"] for r in records),
        name=sum(r["reading_seconds"] for r in records),
    )


def deploy(sources, answers):
    output = {}
    for k, rows in answers.items():
        books = sorted({s["book"] for s in sources[k]})
        r = results(rows)
        r["by_book"] = {
            b: results([q for s, q in zip(sources[k], rows, strict=True) if s["book"] == b])
            for b in books
        }
        if k == "new":
            perturbed = [row["rotation"] for row in rows]
            r["rotated"] = {
                f: sum(int(x[f]) for x in perturbed) for f in ("active", "restored", "cells")
            }
        output[k] = r
    return output


def grades(part, rows, guesses, ref):
    old = {item["id"]: item for item in read(DECISIONS)}
    out = []
    for i, (src, a) in enumerate(zip(rows, guesses, strict=True)):
        uid = src["id"]
        ink = cv2.integral((np.asarray(acquire(src)) < 186).astype("u1"))
        cols = ref[uid]
        queries = dict(sensor=a["regions"], bare=a["baseline"])
        if part == "test":
            peers = [k for k, p in enumerate(rows) if src["book"] == p["book"]]
            j = peers[(peers.index(i) + 1) % len(peers)]
            partner = guesses[j]
            locations = scale({"size": partner["size"], "items": partner["regions"]}, a["size"])
            queries["exchange"] = [
                dict(item, box=r) for item, r in zip(partner["regions"], locations, strict=True)
            ]
            queries["camera"] = [dict(box=k, role="") for k in old[uid]["camera"]["original"]]
        bits = {}
        for name, output in queries.items():
            xy = [rec["box"] for rec in output]
            c = page(ink, cols, xy, [rec["role"] for rec in output])
            assert c["match"] == check(cols, xy)
            bits[name] = c
        out.append(dict(id=uid, book=src["book"], **bits))
    totals = {key: aggregate([(r["book"], r[key]) for r in out]) for key in queries}
    return out, totals


def assess_names(rows, guesses, heads):
    names = set("".join(s for split in ("fit", "dev", "test") for s in references(split, SUBJECTS)))
    _, _, alph = recount(PREVIOUS_COLUMNS)
    items = [(r, g) for r, g in zip(rows, guesses, strict=True) if r["id"] in heads]
    results = []
    for i, (r, g) in enumerate(items):
        allowed = heads[r["id"]]
        peers = [j for j, (s, _) in enumerate(items) if r["book"] == s["book"]]
        j = peers[(peers.index(i) + 1) % len(peers)]
        sender = items[j][1]
        guesses = {**g["readings"], "exchange": sender["readings"]["all"]}
        record = dict(
            id=r["id"],
            donor=sender["id"],
            subject=allowed,
            book=r["book"],
            repeat=bool(set(allowed) & names),
            represented={k: int(bool(set(allowed) & v)) for k, v in alph.items()},
            answers=guesses,
            hits={k: hits(v, allowed) for k, v in guesses.items()},
        )
        results.append(record)

    def summary(records):
        if not records:
            return dict(n=0)
        arms = records[0]["hits"]
        totals = {
            k: {t: sum(r["hits"][k][t] for r in records) for t in records[0]["hits"][k]} for k in arms
        }
        differences = {}
        for name in arms:
            d = [r["hits"]["all"]["hit"] - r["hits"][name]["hit"] for r in records]
            differences[name] = exact(d.count(1), d.count(-1), len(d))
        return dict(
            n=len(records),
            represented={k: sum(r["represented"][k] for r in records) for k in alph},
            scores=totals,
            paired=differences,
            first_miss=next((r["id"] for r in records if not r["hits"]["all"]["hit"]), None),
        )

    same = summary(results)
    same["unique"] = summary([r for r in results if not r["repeat"]])
    same["repeats"] = summary([r for r in results if r["repeat"]])
    same["books"] = {
        b: summary([r for r in results if r["book"] == b])
        for b in sorted({row["book"] for row in results})
    }
    return results, same


def study(pin):
    if RESULT.exists() or CASES.exists():
        raise FileExistsError("Preserve earlier results")
    started = time.monotonic()
    cv2.setNumThreads(1)
    inputs, answers, pixels = confirm(pin)
    state = deploy(inputs, answers)
    original = {r["id"]: q for r, q in marked_sources("test", GOLD)}
    new, heads = truth(SOURCE, ANNOTATIONS)
    assert len(new) == len(inputs["new"]) and all(new.values()) and all(original.values())
    a, regression = grades("test", inputs["test"], answers["test"], original)
    b, fresh = grades("new", inputs["new"], answers["new"], new)
    scores, subjects = assess_names(inputs["new"], answers["new"], heads)
    intervals = bootstrap(a)

    def threshold(primary):
        return dict(
            f1=primary["f1"] >= 0.85,
            books=min(b["f1"] for b in primary["books"].values()) >= 0.7,
            dark=primary["dark_recall"] >= 0.85,
        )

    checks = {
        "old": dict(
            **threshold(regression["sensor"]),
            controls=state["control"]["active"] <= 2,
            camera=intervals["camera"][0] > 0,
            exchange=intervals["exchange"][0] > 0,
        ),
        "new": dict(
            **threshold(fresh["sensor"]),
            orientation=10 * state["new"]["known_turn"] >= 9 * state["new"]["pages"],
            controls=100 * state["other"]["active"] <= state["other"]["pages"],
        ),
        "transport": {k: pixels[k] == v["marks"] for k, v in state.items()},
    }
    auto = all(all(c.values()) for c in checks.values())
    labels = subjects["scores"]
    allow = (
        auto
        and labels["all"]["hit"] >= 0.75 * len(heads)
        and labels["all"]["hit"] > labels["exchange"]["hit"]
    )
    winner = "recent" if subjects["paired"]["recent"]["limits"][1] < 0 else "all"
    assert sha(FREEZE) == pin and sha(OUTPUT) == read(FREEZE)["replies"]
    write(CASES, dict(test=a, new=b, names=scores))
    write(
        RESULT,
        dict(
            source=SOURCE,
            freeze=pin,
            code=sha(__file__),
            readings=sha(CASES),
            verified=pixels,
            policy=checks,
            automatic=auto,
            suggest=winner if allow else None,
            deployment=state,
            old=regression,
            fresh=fresh,
            old_intervals=intervals,
            column=subjects,
            run=os.getenv("INVOCATION_ID"),
            seconds=time.monotonic() - started,
        ),
    )
    print("complete", sha(RESULT), checks, auto, allow, winner)
    print([(k, v["active"], v["known_turn"], v["pages"]) for k, v in state.items()])
    print(fresh["sensor"]["f1"], fresh["sensor"]["dark_recall"], state["new"]["rotated"])
    print({k: v["hit"] for k, v in labels.items()}, subjects["paired"]["last"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sha")
    study(parser.parse_args().sha)
