"""Measure the direction test with no questions, transcripts, or language evaluations."""

from pathlib import Path
from collections import Counter
import time
import sys
from research.prepare_stream_axis_pages import (
    INDEX,
    checked,
    new_images,
    cpu,
    receipt,
    sha,
    write,
    qualify,
)
from research.calibrate_stream_read_direction import earlier, ROOT, TEMP, ratio
from research.check_stream_folio_gate import sensor, pages, load_rows, save_rows, inspect
from research.check_stream_book_priority import Model, CARD, BASE, IDENTITY


def select(record, photo, request, chart, limit):
    value = ratio(photo) if request and not chart else None
    return dict(
        **record, prior=chart, request=request, axis=value, eligible=value is not None and value <= limit
    )


def summary(rows):
    counts = Counter()
    events = Counter()
    for item in rows:
        key = item["domain"] if item["domain"] != "dictionary" else item["group"]
        layer = "scan" if item["positive"] else "control"
        counts[layer] += 1
        counts[layer + "_request"] += int(item["request"])
        counts[layer + "_chart"] += int(item["prior"])
        counts[layer + "_switch"] += int(item["eligible"])
        if item["request"] and not item["prior"] and not item["eligible"]:
            counts[layer + "_veto"] += 1
        events[key, "images"] += 1
        events[key, "column"] += int(item["eligible"])
        events[key, "chart"] += int(item["prior"])
    groups = {
        k: dict(n=events[k, "images"], column=events[k, "column"], chart=events[k, "chart"])
        for k, _ in events
    }
    return dict(counts=counts, groups=groups)


def original(level, limit):
    p, f, _, _ = earlier()
    prior = load_rows(TEMP / "priority.jsonl.gz", p["rows"])
    raw = load_rows(TEMP / "observed.jsonl.gz", f["rows"])
    result = []
    for old, row, (meta, photo) in zip(prior, raw, pages("test"), strict=True):
        if not all(old[k] == row[k] == value for k, value in meta.items()):
            raise ValueError("changed input cohort")
        d = old["decision"]
        if d["requested"] != (row["layout"]["strength"] >= level) or d["changed_chart"]:
            raise ValueError("different first decision")
        result.append(select(meta, photo, d["requested"], d["chart"], limit))
    assert len(result) == 693
    return result


def separate(pin, level, limit):
    cam, _ = Model.load(CARD, expected=BASE, with_shelf=False, books=True)
    rows = []
    locator = sensor()
    start = time.perf_counter()
    try:
        for meta, photo in new_images(pin):
            prior = cam.books(photo)
            if prior is not None:
                prior.verify()
            observed, _ = inspect(locator, photo)
            row = select(meta, photo, observed.permits(level), prior is not None, limit)
            rows.append(dict(**row, score=observed.strength))
            if len(rows) % 48 == 0:
                print("read", len(rows), round(time.perf_counter() - start, 3))
    finally:
        cam.close()
    return rows


def deployment(previous, fresh):
    x, y = previous["counts"], fresh["counts"]
    return dict(
        first_scan=x["scan"] == 96 and x["scan_switch"] >= 72,
        first_controls=x["control"] == 597 and x["control_switch"] == 0,
        first_charts=x["scan_chart"] == 0 and x["control_chart"] == 115,
        additional_scans=y["scan"] == 48 and y["scan_switch"] >= 36,
        additional_controls=y["control"] >= 192 and y["control_switch"] == 0,
    )


def evaluate(pin):
    t = time.perf_counter()
    cg = cpu()
    end = ROOT / "axis-result.json"
    if end.exists():
        raise FileExistsError(end)
    index = checked(INDEX, pin)
    level, limit = qualify(index["choice"])
    a = original(level, limit)
    b = separate(pin, level, limit)
    if len(b) != index["negative"] + index["positive"]:
        raise ValueError("changed sample size")
    left, right = summary(a), summary(b)
    conditions = deployment(left, right)
    stored = save_rows(TEMP / "axis.jsonl.gz", a + b)
    write(
        end,
        dict(
            index=pin,
            code=sha(Path(__file__)),
            choice=index["choice"],
            preceding=IDENTITY,
            existing=left,
            additional=right,
            conditions=conditions,
            qualified_for_readback=all(conditions.values()),
            rows=stored,
            resources=receipt(cg, t),
        ),
    )
    print(sha(end), conditions, left["counts"], right["counts"], receipt(cg, t))


if __name__ == "__main__":
    evaluate(sys.argv[1])
