"""Can an automatic line camera make a date reachable? Uses fitting pages only."""

from __future__ import annotations
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import fitz
import numpy as np

from radial.ilm import paper, spacing, ink, regions
from radial.ilm.regions import Grid
from research import ilm_biography_data as source
from research.ilm_biography_data import sha, read, write, check, code, pack, unpack, resources
from research.ilm_book_addresses import original, digest

CAPTURE = source.HOME / "optical.json"
PLAN = source.HOME / "optical.md"
FOLDER = source.ROOT_FOLDER / "fit-optical"
RETURNS = FOLDER / "locations.jsonl.gz"
TAGS = ("phase", "adjusted-phase", "rate", "adjusted-rate")


def begin():
    start = perf_counter()
    import cv2

    cv2.setNumThreads(1)
    cpu = resources()
    check(
        not os.environ.get("CUDA_VISIBLE_DEVICES")
        and len(os.sched_getaffinity(0)) == 1
        and cpu["max"] <= 5 << 30
        and cpu["swap.max"] == 0,
        "CPU only",
    )
    return start


def cost(start, bound=5400):
    usage = resources()
    elapsed = perf_counter() - start
    check(usage["swap.peak"] == 0 and usage["peak"] <= 5 << 30 and elapsed < bound, "resources")
    return dict(seconds=elapsed, **usage)


def dependencies(pin, plan):
    counts = source.certified(pin)["counts"]["fit"]
    check(sha(PLAN) == plan, "design")
    js, wasm, state = paper.assets()
    return dict(
        data=pin,
        plan=plan,
        pages=counts["pages"],
        entries=counts["entries"],
        program=sha(Path(__file__)),
        region=sha(Path(regions.__file__)),
        ink=sha(Path(ink.__file__)),
        edition=sha(Path(original.__code__.co_filename)),
        front=sha(Path(paper.__file__)),
        instrument=sha(Path(spacing.__file__)),
        node=subprocess.check_output(["node", "--version"], text=True).strip(),
        assets=[digest(t) for t in (js.encode(), wasm, state)],
        adjustment=sha(spacing.HOOK),
    )


def selected_page(analysis, tag):
    check(tag in TAGS, "camera")
    layout = analysis.layout if tag.startswith("adjusted") else analysis.prior
    return layout, tag.split("-")[-1]


def gridof(layout, sensor):
    if not any(k[("phase", "rate").index(sensor)] for k in layout.bands):
        return None
    return Grid.from_layout(layout, sensor)


def extra_points(page, rows):
    """Use the original line in the publisher data for supervision only."""
    table = page.get_text("rawdict", flags=0)["blocks"]
    scale = 1600 / page.rect.width
    points = []
    for g in rows:
        j, n = g["line"]
        line = table[j]["lines"][n]
        a, b = g["year_offsets"]
        marks = source.face(line)
        check(g["answer"] == "".join(t[0] for t in marks[a:b]), "original year cells")
        rest = []
        for k, (char, _, _, data) in enumerate(marks):
            if a <= k < b or char.isspace() or data.get("synthetic", False):
                continue
            u = fitz.Rect(data["bbox"]) * page.rotation_matrix
            if u.is_empty:
                continue
            rest.append([scale * (u.x0 + u.x1) / 2, scale * (u.y0 + u.y1) / 2])
        points.append(rest)
    return points


def centres(boxes):
    return [[(a + c) / 2, (b + d) / 2] for a, b, c, d in boxes]


def teacher(grid, entry, extra):
    info = {"id": entry["id"]}
    for label in ("heading", "date"):
        loc = None if grid is None else grid.nearest(entry[label + "_box"])
        stat = dict(index=-1, hit=0, covered=0, total=len(entry[label + "_cells"]), other=0, iou=0.0)
        if loc is not None:
            count = grid.centres(loc.address, centres(entry[label + "_cells"]))
            stat.update(index=loc.index, hit=int(loc.hit), covered=int(count.sum()), iou=loc.area)
            if label == "date":
                stat["other"] = int(grid.centres(loc.address, extra).sum())
        info[label] = stat
    return info


def totals(rows):
    q = Counter()
    for r in rows:
        a, b = r["heading"], r["date"]
        all_date = int(b["total"] == b["covered"] == 4)
        all_title = int(a["total"] == a["covered"])
        clean = int(all_date and not b["other"])
        q.update(
            entries=1,
            heading=a["hit"],
            date=b["hit"],
            joint=a["hit"] * b["hit"],
            complete_heading=all_title,
            complete_date=all_date,
            complete_both=all_title * all_date,
            clean_date=clean,
            clean_and_joint=clean * a["hit"] * b["hit"],
            dates_with_extra=int(bool(b["other"])),
        )
    return q


def decide(results):
    active = {}
    for name in TAGS:
        z = results[name]
        n = z["entries"]
        active[name] = (
            n > 0
            and 5 * z["joint"] >= 4 * n
            and 4 * z["complete_date"] >= 3 * n
            and 5 * z["clean_date"] >= 3 * n
        )
    pick = max((name for name in TAGS if active[name]), key=lambda k: results[k]["joint"], default=None)
    return dict(thresholds=active, choice=pick)


def capture(page, row, timing):
    leaf = row["page"]
    check(leaf == page.number + 1, "source")
    t = perf_counter()
    image = original(page).convert("RGBA")
    raw = digest(image.tobytes())
    timing["render"] += perf_counter() - t
    t = perf_counter()
    problem = None
    try:
        analysis = spacing.analyze(image, both=True)
    except ValueError as e:
        if str(e) not in {"Too many crops", "Page area", "Page too long", "No glyphs detected"}:
            raise
        problem = str(e)
        analysis = None
    timing["measure"] += perf_counter() - t
    t = perf_counter()
    # Finalise the source-only index before looking at any artist's rectangle.
    layers = {}
    table = {}
    for tag in TAGS:
        sensor = gridof(*selected_page(analysis, tag)) if analysis else None
        stamp = "empty" if sensor is None else digest(sensor.boxes.tobytes() + sensor.lines.tobytes())
        table[tag] = stamp
        layers.setdefault(stamp, sensor)
    output = FOLDER / (str(leaf) + ".npz")
    arrays = {}
    for mark, grid in layers.items():
        if grid is not None:
            arrays[mark + "-boxes"] = grid.boxes
            arrays[mark + "-lines"] = grid.lines
    np.savez_compressed(output, **arrays)
    timing["index"] += perf_counter() - t
    t = perf_counter()
    results = {}
    entries = row["entries"]
    more = extra_points(page, entries)
    for mark, grid in layers.items():
        loc = [teacher(grid, entry, off) for entry, off in zip(entries, more, strict=True)]
        results[mark] = dict(cells=len(grid.lines) if grid is not None else 0, locations=loc)
    timing["geometry"] += perf_counter() - t
    return dict(
        page=leaf,
        group=row["group"],
        pixels=raw,
        width=image.width,
        height=image.height,
        problem=problem,
        changed=bool(analysis and analysis.spacing.get("trigger")),
        cameras=table,
        address=sha(output),
        states=results,
    )


def verified(pin):
    check(sha(CAPTURE) == pin, "camera totals")
    s = read(CAPTURE)
    r = s["bindings"]
    check(r == dependencies(r["data"], r["plan"]) and sha(RETURNS) == s["ledger"], "bindings")
    return s


def run(data, plan):
    t = begin()
    cfg = dependencies(data, plan)
    check(not FOLDER.exists() and not CAPTURE.exists(), "retain earlier measurement")
    FOLDER.mkdir()
    counts = {tag: Counter() for tag in TAGS}
    ledger = []
    timing = Counter()
    with fitz.open(source.BOOK) as doc:
        for i, request in enumerate(source.inputs(data, "fit", training=True), 1):
            leaf = request["page"]
            reply = capture(doc[leaf - 1], request, timing)
            ledger.append(reply)
            for name, mark in reply["cameras"].items():
                r = reply["states"][mark]
                counts[name].update(totals(r["locations"]))
                counts[name].update(pages=1, cells=r["cells"], missing=int(not r["cells"]))
            if i % 20 == 0:
                print(i, cfg["pages"], round(perf_counter() - t, 2), flush=True)
    check(
        all(s["entries"] == cfg["entries"] and s["pages"] == cfg["pages"] for s in counts.values()),
        "every request",
    )
    pack(RETURNS, ledger)
    check(code(list(unpack(RETURNS))) == code(ledger), "independent file round trip")
    choice = decide(counts)
    write(
        CAPTURE,
        dict(
            bindings=cfg,
            ledger=sha(RETURNS),
            counts=counts,
            timing=timing,
            triggers=sum(r["changed"] for r in ledger),
            failures=Counter(r["problem"] for r in ledger if r["problem"]),
            decision=choice,
            cost=cost(t),
        ),
    )
    print(sha(CAPTURE), choice)


if __name__ == "__main__":
    run(*sys.argv[1:])
