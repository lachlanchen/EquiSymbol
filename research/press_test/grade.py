"""Score only a closed set of outputs. A source-address hit must display every mark."""

from collections import Counter
from statistics import median
import sys

import numpy as np
from rapidfuzz.distance import LCSseq

from . import study as s, seal
from .study import c


def mapping(boxes, areas):
    """Half-open original advances. Partial copies do not earn whole interval credit."""
    if not boxes:
        return []
    board = np.asarray(areas, dtype=float)
    points = np.asarray(boxes, dtype=float)
    x, y = ((points[:, :2] + points[:, 2:]) / 2).T
    hit = (
        (board[:, 0] <= x[:, None])
        & (x[:, None] < board[:, 2])
        & (board[:, 1] <= y[:, None])
        & (y[:, None] < board[:, 3])
    )
    assert (hit.sum(1) <= 1).all()
    return np.where(hit.any(1), hit.argmax(1), -1).tolist()


def gloss(passage, area, question, result):
    def visible(i):
        return i < 0 or not passage[i].isspace()

    def positions(span):
        return tuple(i for i in range(*span) if visible(i))

    first = positions(question["span"])
    sites = [positions(span) for span in question["sites"]]
    assert first and sites and first in sites
    done = bool(result["complete"])
    text = result["text"]
    available = text is not None
    typed = int(done and available and s.normalize(text) in question["strings"])
    out = dict(
        status=result["status"],
        stop=result["stop"],
        complete=int(done),
        transcription=int(available),
        literal=typed,
        seconds=result["seconds"],
        frame=result["frame"],
    )
    if result["route"] == "ink":
        truth = s.normalize(passage[slice(*question["span"])])
        guess = "" if not available else s.normalize(text)
        return dict(
            out,
            hit=typed,
            first=int(done and truth == guess),
            ordered=max(similarity(guess, w) for w in question["strings"]),
            units=len(guess),
        )
    if result["route"] == "navigate" and result["form"] in ("typed", "glyphs"):
        # The public response has a reversible one-to-one ordered rendering.
        if result["source"]:
            assert len(result["source"]) == len(passage)
        sites_read = list(range(len(result["source"])))
    else:
        sites_read = mapping(result["source"], area)
    grid = tuple(i for i in sites_read if visible(i))
    recognized = set(grid) - {-1}
    returned = (
        ()
        if not done
        else tuple(i for i in sites_read[slice(*result["interval"])] if visible(i))
    )
    valid = -1 not in returned and len(set(returned)) == len(returned)
    assert (
        not done
        or len(result["boxes"]) == result["interval"][1] - result["interval"][0]
    )
    acceptable = int(done and valid and returned in sites)
    if result["route"] == "navigate" and result["form"] == "typed":
        assert acceptable == typed
    support = any(set(gold) <= recognized for gold in sites)
    assert acceptable <= support
    return dict(
        out,
        hit=acceptable,
        first=int(done and valid and returned == first),
        ordered=max(similarity(returned, item) for item in sites),
        units=len(returned),
        valid=int(done and valid),
        unmapped=returned.count(-1),
        duplicates=int(len(set(returned)) != len(returned)),
        support=int(support),
        visible=len(recognized),
        cells=sum(not ch.isspace() for ch in passage),
        first_marks=len(first),
        present=len(recognized.intersection(first)),
    )


def similarity(a, b):
    return 2 * LCSseq.similarity(a, b) / (len(a) + len(b))


def public(rows):
    n = len(rows)
    pairs = list(zip(rows[::2], rows[1::2], strict=True))
    assert all(
        a["article"] == b["article"] and a["question"] != b["question"]
        for a, b in pairs
    )
    columns = (
        "hit",
        "first",
        "complete",
        "literal",
        "transcription",
        "support",
        "present",
        "first_marks",
        "visible",
        "cells",
        "valid",
        "duplicates",
        "unmapped",
    )
    totals = {key: sum(r[key] for r in rows) for key in columns if key in rows[0]}
    for field in ("hit", "first", "support"):
        if field in totals:
            totals[field + "_pairs"] = sum(a[field] * b[field] for a, b in pairs)
    if "present" in totals:
        totals["first_site_fraction"] = totals["present"] / totals["first_marks"]
        totals["page_fraction"] = totals["visible"] / totals["cells"]
        totals["readable_misses"] = totals["support"] - totals["hit"]
    totals.update(
        n=n,
        articles=len(pairs),
        stops=Counter(z["stop"] for z in rows),
        f1=sum(q["ordered"] for q in rows) / n,
        read_s=sum(z["seconds"] for z in rows),
        frame_s=sum(z["frame"] for z in rows),
        median_read_s=median(z["seconds"] for z in rows),
        median_all_s=median(z["seconds"] + z["frame"] for z in rows),
    )
    return totals


def values(rows):
    return np.asarray([r["hit"] for r in rows], int).reshape(-1, 2).prod(axis=1)


def compare(cases):
    n = len(next(iter(cases.values()))) // 2
    indices = np.random.Generator(np.random.PCG64(s.SEED)).integers(
        0, n, size=(10000, n)
    )
    data = {k: values(a) for k, a in cases.items()}

    def paired(x, y):
        delta = x - y
        return dict(
            gains=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            mean=float(delta.mean()),
            interval=np.percentile(delta[indices].mean(axis=1), [2.5, 97.5]).tolist(),
        )

    # All ordinary inputs are compared with that reader's text. Keep the
    # generative comparison separate because it is scored on spelling.
    result = {}
    for name, x in data.items():
        route, form = name.split("/")
        if route == "ink" or form == "typed":
            continue
        other = route + "/typed"
        result[name + " - " + other] = paired(x, data[other])
        if route == "navigate" and "transfer/" + form in data:
            result[name + " - transfer/" + form] = paired(x, data["transfer/" + form])
    if "navigate/typed" in data:
        result["navigate/typed - transfer/typed"] = paired(
            data["navigate/typed"], data["transfer/typed"]
        )
    return result


def direction(summary):
    route = "navigate" if "navigate/typed" in summary else "transfer"
    read = summary[route + "/typed"]
    image = {}
    for name in ("serif", "jpeg"):
        r = summary[route + "/" + name]
        image[name] = dict(
            localize=bool(
                5 * r["hit_pairs"] < 4 * read["hit_pairs"]
                or 10 * r["present"] < 9 * r["first_marks"]
            )
        )
    return dict(
        native=route,
        images=image,
        alignment=any(v["localize"] for v in image.values()),
        language=bool(4 * read["hit_pairs"] < read["articles"]),
    )


def measurements(data, pages, ledgers):
    answers = s.records(data, "answers.gz")
    outcomes = {}
    for route, ledger in ledgers.items():
        rows = s.records(ledger, route + ".gz")
        next_row = iter(rows)
        for page, gold in zip(pages, answers, strict=True):
            assert page["id"] == gold["id"]
            for item, q in zip(page["questions"], gold["questions"], strict=True):
                assert item["q"] == q["q"] and item["id"] == q["id"]
                for form in (
                    seal.write.FORMS if route == "ink" else seal.native.FORMS[route]
                ):
                    r = next(next_row)
                    assert (r["id"], r["question"], r["form"], r["route"]) == (
                        page["id"],
                        item["id"],
                        form,
                        route,
                    )
                    g = gloss(page["passage"], gold["areas"][form], q, r)
                    name = route + "/" + form
                    outcomes.setdefault(name, []).append(
                        dict(g, arm=name, article=page["id"], question=q["id"])
                    )
        assert next(next_row, None) is None
    return outcomes


def main(pin):
    t, b = s.begin("result", s.R / "grade.py", s.path("seal"))
    closed = s.read("seal", pin)
    compared, measured, data, pages, ledgers = seal.originals(closed["write"])
    assert closed["verified"] and closed["reservation"] == measured["reservation"]
    for key, ledger in ledgers.items():
        assert closed["checks"][key]["files"] == ledger["files"]
        for filename in ledger["files"]:
            s.checked(ledger, filename)
    observed = measurements(data, pages, ledgers)
    summary = {k: public(rows) for k, rows in observed.items()}
    deltas = compare(observed)
    all_rows = [r for rows in observed.values() for r in rows]
    assert closed["calls"] == len(all_rows)
    files = {"grades.gz": c.rows(s.W / "grades.gz", all_rows)}
    print({k: (v["hit"], v["hit_pairs"]) for k, v in summary.items()}, flush=True)
    s.done(
        "result",
        t,
        b,
        seal=pin,
        source=closed["reservation"],
        summary=summary,
        paired=deltas,
        decision=direction(summary),
        calls=len(all_rows),
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
