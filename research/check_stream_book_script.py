"""Offline held routing. No transcription, answer or trained follow-up reader is loaded."""

import sys
import time
from collections import Counter
from dataclasses import asdict
from itertools import chain

from radial.stream_unified import Model, IDENTITY
from research.calibrate_stream_book_script import (
    ROOT,
    TEMP,
    BASE,
    LAST,
    checked_choice,
    cpu,
    receipt,
    setup,
    sha,
    write,
)
from research.check_stream_book_priority import CARD
from research.prepare_stream_book_script import gallery, verified
from research.check_stream_folio_gate import checked, load_rows, save_rows, pages
from research.prepare_stream_axis_pages import new_images

RESULT = ROOT / "han-result.json"


def rescore(agent, reader, fraction):
    last = checked(ROOT / "axis-result.json", LAST)
    bucket = load_rows(TEMP / "axis.jsonl.gz", last["rows"])
    sources = chain(pages("test"), new_images(last["index"]))
    out = []
    for previous, (meta, image) in zip(bucket, sources, strict=True):
        if any(previous[k] != value for k, value in meta.items()):
            raise ValueError("unmatched historical source")
        row = dict(**meta, prior=previous["prior"], active=False, observed=None)
        if previous["eligible"]:
            chart = agent.books(image)
            if chart is not None:
                raise ValueError("changed chart response")
            vote, _ = reader.survey(image)
            if vote.ideographs is None or vote.direction != previous["axis"]:
                raise ValueError("different earlier gate")
            row.update(active=vote.accept(fraction), observed=asdict(vote))
        out.append(row)
    if len(out) != 1029:
        raise ValueError("incomplete earlier panels")
    return out


def test(agent, reader, fraction, pin):
    rows = []
    t = time.perf_counter()
    for meta, page in gallery(pin):
        chart = agent.books(page)
        if chart is not None:
            chart.verify()
            event = dict(prior=True, active=False, observed=None)
        else:
            vote, _ = reader.survey(page)
            event = dict(prior=False, active=vote.accept(fraction), observed=asdict(vote))
        rows.append(dict(**meta, **event))
        if len(rows) % 64 == 0:
            print("new", len(rows), round(time.perf_counter() - t, 2))
    return rows


def summary(rows):
    groups = {}
    totals = Counter()
    for row in rows:
        group = "ancient" if row["positive"] else row["group"]
        g = groups.setdefault(group, Counter())
        g["n"] += 1
        g["columns"] += int(row["active"])
        g["chart"] += int(row["prior"])
        totals["accepted"] += int(row["active"] and row["positive"])
        totals["error"] += int(row["active"] and not row["positive"])
        totals["chart"] += int(row["prior"])
        totals["veto"] += int(
            row["observed"] is not None
            and row["observed"]["ideographs"] is not None
            and not row["active"]
        )
        totals["target"] += int(row["positive"])
        totals["control"] += int(not row["positive"])
    return dict(totals=totals, groups=groups)


def evaluate(pin):
    start = time.perf_counter()
    cg = cpu()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    index = verified(pin)
    fraction = checked_choice(index["choice"])
    agent, _ = Model.load(CARD, expected=BASE, with_shelf=False, books=True)
    try:
        reader = setup(agent.model.camera.reader)
        old = rescore(agent, reader, fraction)
        print("regression", len(old), round(time.perf_counter() - start, 2))
        additional = test(agent, reader, fraction, pin)
    finally:
        agent.close()
    if len(additional) != 48 + sum(x["kept"] for x in index["controls"].values()):
        raise ValueError("incomplete additional sample")
    combined = old + additional
    if len({r["sha"] for r in combined}) != len(combined):
        raise ValueError("overlap")
    groups = {"first": summary(old[:693]), "second": summary(old[693:]), "third": summary(additional)}
    first, second, third = [v["totals"] for v in groups.values()]
    decisions = dict(
        first=first["target"] == 96
        and first["accepted"] >= 72
        and first["error"] == 0
        and first["chart"] == 115,
        second=second["target"] == 48 and second["accepted"] >= 36 and second["error"] == 0,
        third=third["target"] == 48 and third["accepted"] >= 36 and third["error"] == 0,
    )
    proper = save_rows(TEMP / "han.jsonl.gz", combined)
    write(
        RESULT,
        dict(
            choice=index["choice"],
            panel=pin,
            previous=LAST,
            chart=IDENTITY,
            code=sha(__file__),
            summaries=groups,
            decisions=decisions,
            rows=proper,
            qualified_for_readback=all(decisions.values()),
            resources=receipt(cg, start),
        ),
    )
    print(sha(RESULT), decisions, first, second, third, receipt(cg, start))


if __name__ == "__main__":
    evaluate(sys.argv[1])
